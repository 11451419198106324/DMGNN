import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch_geometric.utils import dropout_edge


class FeatureExtractor(nn.Module):
    def __init__(self, input_dim, hidden_dim, dim_mod1, dim_mod2, num_layers=4, heads=6, dropout_p=0.4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.num_layers = num_layers
        self.dim_mod1 = dim_mod1
        self.dim_mod2 = dim_mod2
        self.dropout_p = dropout_p

        fused_dim = hidden_dim * heads

        self.mod1_mlp = nn.Sequential(
            nn.Linear(dim_mod1, fused_dim * 2),
            nn.ELU(),
            nn.BatchNorm1d(fused_dim * 2),
            nn.Dropout(dropout_p),
            nn.Linear(fused_dim * 2, fused_dim),
            nn.BatchNorm1d(fused_dim),
        )

        self.mod2_mlp = nn.Sequential(
            nn.Linear(dim_mod2, fused_dim * 2),
            nn.ELU(),
            nn.BatchNorm1d(fused_dim * 2),
            nn.Dropout(dropout_p),
            nn.Linear(fused_dim * 2, fused_dim),
            nn.BatchNorm1d(fused_dim),
        )

        self.attn_mod1 = nn.Sequential(
            nn.Linear(fused_dim, fused_dim // 4),
            nn.ELU(),
            nn.Linear(fused_dim // 4, 1),
        )
        self.attn_mod2 = nn.Sequential(
            nn.Linear(fused_dim, fused_dim // 4),
            nn.ELU(),
            nn.Linear(fused_dim // 4, 1),
        )

        self.fusion_mlp = nn.Sequential(
            nn.Linear(fused_dim * 3, fused_dim),
            nn.BatchNorm1d(fused_dim),
            nn.ELU(),
            nn.Dropout(dropout_p),
        )

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.res_projs = nn.ModuleList()

        in_dim = fused_dim
        for _ in range(num_layers):
            out_dim = hidden_dim * heads
            self.convs.append(GATv2Conv(in_dim, hidden_dim, heads=heads, concat=True, edge_dim=1))
            self.bns.append(nn.BatchNorm1d(out_dim))
            self.res_projs.append(nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity())
            in_dim = out_dim

        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x, edge_index, edge_weight=None):
        x_mod1 = x[:, :self.dim_mod1]
        x_mod2 = x[:, self.dim_mod1:self.dim_mod1 + self.dim_mod2]

        h1 = self.mod1_mlp(x_mod1)
        h2 = self.mod2_mlp(x_mod2)

        w1 = self.attn_mod1(h1)
        w2 = self.attn_mod2(h2)
        attn_weights = F.softmax(torch.cat([w1, w2], dim=1), dim=1)

        h_fused = h1 * attn_weights[:, 0:1] + h2 * attn_weights[:, 1:2]
        x = self.fusion_mlp(torch.cat([h_fused, h1, h2], dim=1))

        edge_attr = edge_weight.unsqueeze(1) if edge_weight is not None else None
        xs = [x]

        for i in range(self.num_layers):
            res = self.res_projs[i](x)
            x = self.convs[i](x, edge_index, edge_attr=edge_attr)
            x = self.bns[i](x)
            x = F.elu(x)
            x = self.dropout(x)
            x = x + res
            xs.append(x)

        return torch.cat(xs, dim=1)


class ContrastiveHeads(nn.Module):
    def __init__(self, gnn_output_dim, projection_dim, temperature, dim_mod1, dim_mod2):
        super().__init__()
        self.temperature = temperature
        self.dim_mod1 = dim_mod1
        self.dim_mod2 = dim_mod2

        self.projection_view = nn.Sequential(
            nn.Linear(gnn_output_dim, projection_dim * 4),
            nn.ELU(),
            nn.Dropout(0.4),
            nn.Linear(projection_dim * 4, projection_dim * 2),
            nn.ELU(),
            nn.Linear(projection_dim * 2, projection_dim),
        )

        self.projection_mod1 = nn.Sequential(
            nn.Linear(dim_mod1, projection_dim * 2),
            nn.ELU(),
            nn.Linear(projection_dim * 2, projection_dim),
        )

        self.projection_mod2 = nn.Sequential(
            nn.Linear(dim_mod2, projection_dim * 2),
            nn.ELU(),
            nn.Linear(projection_dim * 2, projection_dim),
        )

    def forward(self, x_raw, h_gnn):
        z_view = self.projection_view(h_gnn)

        x_mod1 = x_raw[:, :self.dim_mod1]
        x_mod2 = x_raw[:, self.dim_mod1:self.dim_mod1 + self.dim_mod2]

        z_mod1 = self.projection_mod1(x_mod1)
        z_mod2 = self.projection_mod2(x_mod2)

        return F.normalize(z_view, dim=1), F.normalize(z_mod1, dim=1), F.normalize(z_mod2, dim=1)

    def compute_info_nce_loss(self, z1, z2, batch_size=2048):
        n = z1.size(0)

        if n > batch_size:
            idx = torch.randperm(n, device=z1.device)[:batch_size]
            z1 = z1[idx]
            z2 = z2[idx]
            n = batch_size

        if n <= 1:
            return torch.tensor(0.0, device=z1.device)

        logits = torch.mm(z1, z2.t()) / max(self.temperature, 1e-8)
        labels = torch.arange(n, device=z1.device)

        return F.cross_entropy(logits, labels)


class FocalLoss(nn.Module):
    def __init__(self, gamma=4.0, alpha=None, reduction="mean", label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        if self.label_smoothing > 0:
            num_classes = inputs.size(1)
            targets_onehot = F.one_hot(targets, num_classes).float()
            targets_onehot = targets_onehot * (1.0 - self.label_smoothing) + self.label_smoothing / num_classes
            logpt = F.log_softmax(inputs, dim=1)
            logpt = (targets_onehot * logpt).sum(dim=1)
        else:
            if inputs.dim() > 2:
                inputs = inputs.view(inputs.size(0), inputs.size(1), -1)
                inputs = inputs.transpose(1, 2).contiguous().view(-1, inputs.size(1))

            targets = targets.view(-1, 1)
            logpt = F.log_softmax(inputs, dim=1).gather(1, targets).view(-1)

        pt = logpt.exp()

        if self.alpha is not None:
            alpha = self.alpha.to(inputs.device).type_as(inputs)
            at = alpha.gather(0, targets.data.view(-1))
            logpt = logpt * at

        loss = -1.0 * (1.0 - pt) ** self.gamma * logpt

        if self.reduction == "mean":
            return loss.mean()
        return loss.sum()


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5, reduction="mean"):
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction

    def forward(self, inputs, targets):
        inputs = F.softmax(inputs, dim=1)
        num_classes = inputs.size(1)

        targets_onehot = F.one_hot(targets, num_classes).float()

        intersection = (inputs * targets_onehot).sum(dim=0)
        union = inputs.sum(dim=0) + targets_onehot.sum(dim=0)

        dice_loss = 1.0 - (2.0 * intersection + self.smooth) / (union + self.smooth)

        if self.reduction == "mean":
            return dice_loss.mean()
        return dice_loss.sum()


class MultimodalGNN(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim=64,
        output_dim=6,
        dim_mod1=0,
        dim_mod2=0,
        num_layers=3,
        heads=4,
        temperature=0.1,
        drop_edge_p=0.4,
        gcl_weight=0.1,
        align_weight=0.5,
        dice_weight=0.3,
        projection_dim=64,
        pretrain_clusters=None,
        focal_gamma=4.0,
        alpha=None,
        label_smoothing=0.0,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.heads = heads
        self.output_dim = output_dim
        self.dim_mod1 = dim_mod1
        self.dim_mod2 = dim_mod2

        self.drop_edge_p = drop_edge_p
        self.gcl_weight = gcl_weight
        self.align_weight = align_weight
        self.dice_weight = dice_weight

        self.num_layers_total = num_layers + 1

        self.feature_extractor = FeatureExtractor(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dim_mod1=dim_mod1,
            dim_mod2=dim_mod2,
            num_layers=num_layers,
            heads=heads,
            dropout_p=0.4,
        )

        gnn_output_dim = (hidden_dim * heads) * (num_layers + 1)
        pretrain_clusters = pretrain_clusters or output_dim * 3

        self.pre_head = nn.Linear(gnn_output_dim, pretrain_clusters)
        self.classifier = GATv2Conv(gnn_output_dim, output_dim, heads=1, concat=False, edge_dim=1)

        self.contrastive_heads = ContrastiveHeads(
            gnn_output_dim=gnn_output_dim,
            projection_dim=projection_dim,
            temperature=temperature,
            dim_mod1=dim_mod1,
            dim_mod2=dim_mod2,
        )

        self.focal_loss = FocalLoss(
            gamma=focal_gamma,
            alpha=alpha,
            label_smoothing=label_smoothing,
        )
        self.dice_loss = DiceLoss()

    def forward(self, x, edge_index, edge_weight=None):
        features = self.feature_extractor(x, edge_index, edge_weight)
        edge_attr = edge_weight.unsqueeze(1) if edge_weight is not None else None
        logits = self.classifier(features, edge_index, edge_attr=edge_attr)
        return logits, features

    def forward_pretrain(self, x, edge_index, edge_weight=None):
        features = self.feature_extractor(x, edge_index, edge_weight)
        return self.pre_head(features)

    def compute_losses(self, x_raw, edge_index, edge_weight, y_true, train_idx, scaler):
        rand_factor = (1.0 + 0.2 * (2.0 * torch.rand(1) - 1.0)).item()
        dynamic_p = max(0.0, min(1.0, self.drop_edge_p * rand_factor))

        aug_edge_index, edge_mask = dropout_edge(edge_index, p=dynamic_p, training=self.training)
        aug_edge_weight = edge_weight[edge_mask] if edge_weight is not None else None

        x_raw_noisy = x_raw + 0.05 * torch.randn_like(x_raw)

        with torch.amp.autocast(
            device_type="cuda" if torch.cuda.is_available() else "cpu",
            enabled=torch.cuda.is_available(),
        ):
            out_aug, h_aug = self.forward(x_raw_noisy, aug_edge_index, aug_edge_weight)

            y_train = y_true[train_idx] - 1

            clf_loss = self.focal_loss(out_aug[train_idx], y_train)
            clf_loss = clf_loss + self.dice_weight * self.dice_loss(out_aug[train_idx], y_train)

            with torch.no_grad():
                _, h_orig_no_grad = self.forward(x_raw, edge_index, edge_weight)

            z_view_orig, z_mod1_orig, z_mod2_orig = self.contrastive_heads(x_raw, h_orig_no_grad)
            z_view_aug, _, _ = self.contrastive_heads(x_raw, h_aug)

            view_loss = self.contrastive_heads.compute_info_nce_loss(
                z_view_orig[train_idx], z_view_aug[train_idx]
            )
            align_loss = self.contrastive_heads.compute_info_nce_loss(
                z_mod1_orig[train_idx], z_mod2_orig[train_idx]
            )

            contrastive_loss = view_loss + self.align_weight * align_loss
            total_loss = clf_loss + self.gcl_weight * contrastive_loss

        scaler.scale(total_loss).backward()

        return total_loss.item(), clf_loss.item(), contrastive_loss.item(), out_aug[train_idx].detach()

