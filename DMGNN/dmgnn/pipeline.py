import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import SpectralClustering
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.loader import NeighborLoader
from tqdm import tqdm

from .constants import device
from .data import (
    get_positional_encoding,
    load_gt_from_mat,
    load_multimodal_data,
    normalize_features,
    preprocess_and_create_graph,
    split_data_by_sample_count_v2,
)
from .diffusion import DenoiseResNetMLP, DenoisingDiffusion
from .evaluate import (
    apply_dense_crf,
    build_precomputed_affinity_from_graph,
    evaluate_metrics,
    evaluate_model,
    full_predict_probs,
    generate_classification_map,
)
from .models import DiceLoss, FocalLoss, MultimodalGNN
from .train import train_epoch
from .utils import Logger, safe_torch_load, set_seed, setup_logging


def main(args):
    log_dir = setup_logging(args)
    set_seed(args.seed)

    mat_path = args.mat_path
    lidar_path = args.lidar_path
    gt_path = args.gt_path

    num_classes = args.num_classes

    data_gt = load_gt_from_mat(gt_path)
    gt_flat = data_gt.flatten()

    valid_mask = (gt_flat > 0) & (gt_flat <= num_classes)
    valid_indices = np.where(valid_mask)[0]

    y_valid = gt_flat[valid_indices]
    y_valid_mapped = torch.tensor(y_valid, dtype=torch.long)

    print("\n--- Splitting real labeled pixels by fixed samples per class ---")
    train_idx, val_idx, test_idx = split_data_by_sample_count_v2(
        y_valid_mapped,
        n_samples_per_class=args.n_samples_train,
        n_samples_per_class_val=args.n_samples_val,
    )

    train_global_indices = valid_indices[train_idx.numpy()]

    combined_features, original_shape, dim_hsi, dim_lidar = load_multimodal_data(
        mat_path,
        lidar_path,
        train_global_indices,
        pca_components=args.pca_components,
        wavelet_basis=args.wavelet_basis,
    )

    print(f"Feature dimensions before graph construction: HSI={dim_hsi}, LiDAR={dim_lidar}")

    print("\n--- Building spectral-spatial multimodal graph ---")
    graph, preprocess_info = preprocess_and_create_graph(
        combined_features,
        data_gt,
        original_shape,
        train_idx,
        num_classes=num_classes,
        n_neighbors=args.n_neighbors,
        beta=args.beta,
    )

    graph.x = normalize_features(graph.x, dim_hsi, train_idx)

    feature_dim_before_pe = graph.x.shape[1]
    graph.x = get_positional_encoding(graph.x, graph.pos, args.pe_dim)
    actual_pe_dim = graph.x.shape[1] - feature_dim_before_pe

    dim_mod1 = dim_hsi
    dim_mod2 = dim_lidar + actual_pe_dim

    print(f"Model input dimensions: HSI branch={dim_mod1}, LiDAR branch={dim_mod2}")

    graph = graph.to(device)
    train_idx = train_idx.to(device)
    val_idx = val_idx.to(device)
    test_idx = test_idx.to(device)

    print("\n--- Starting class-conditional diffusion model training ---")
    feature_dim = graph.num_features

    denoise_model = DenoiseResNetMLP(
        feature_dim=feature_dim,
        num_classes=num_classes,
        hidden_dim=args.diffusion_hidden_dim,
        num_res_blocks=args.diffusion_res_blocks,
    ).to(device)

    diffusion_model_path = os.path.join(log_dir, args.diffusion_model_path)

    if not args.force_train_diffusion and os.path.exists(diffusion_model_path):
        print(f"Loading existing diffusion model from {diffusion_model_path}...")
        denoise_model.load_state_dict(safe_torch_load(diffusion_model_path, map_location=device))
    else:
        diffusion = DenoisingDiffusion(
            denoise_model,
            T=args.diffusion_T,
            feature_dim=feature_dim,
        )

        diffusion_optimizer = torch.optim.Adam(
            denoise_model.parameters(),
            lr=args.diffusion_lr,
        )
        diffusion_scaler = torch.amp.GradScaler(enabled=torch.cuda.is_available())

        diffusion_train_features = graph.x[train_idx]
        diffusion_train_labels = graph.y[train_idx] - 1

        diffusion_dataset = TensorDataset(diffusion_train_features, diffusion_train_labels)
        diffusion_loader = DataLoader(
            diffusion_dataset,
            batch_size=args.diffusion_batch_size,
            shuffle=True,
        )

        best_diffusion_loss = float("inf")
        diffusion_patience_counter = 0

        for epoch in range(args.diffusion_epochs):
            denoise_model.train()
            total_loss = 0.0

            pbar = tqdm(
                diffusion_loader,
                desc=f"Diffusion Epoch {epoch + 1}/{args.diffusion_epochs}",
                leave=False,
            )

            for batch_features, batch_labels in pbar:
                diffusion_optimizer.zero_grad()

                if args.diffusion_input_noise > 0:
                    batch_features = batch_features + torch.randn_like(batch_features) * args.diffusion_input_noise

                with torch.amp.autocast(
                    device_type="cuda" if torch.cuda.is_available() else "cpu",
                    enabled=torch.cuda.is_available(),
                ):
                    loss = diffusion.loss(batch_features, batch_labels)

                diffusion_scaler.scale(loss).backward()
                diffusion_scaler.step(diffusion_optimizer)
                diffusion_scaler.update()

                total_loss += loss.item()

            avg_loss = total_loss / max(1, len(diffusion_loader))

            if avg_loss < best_diffusion_loss - 1e-5:
                best_diffusion_loss = avg_loss
                diffusion_patience_counter = 0
                torch.save(denoise_model.state_dict(), diffusion_model_path)
            else:
                diffusion_patience_counter += 1

            if diffusion_patience_counter >= args.diffusion_patience:
                print(f"Diffusion early stopping at epoch {epoch + 1}")
                break

        denoise_model.load_state_dict(safe_torch_load(diffusion_model_path, map_location=device))
        torch.cuda.empty_cache()

    diffusion = DenoisingDiffusion(
        denoise_model,
        T=args.diffusion_T,
        feature_dim=feature_dim,
    )

    print("\n--- Dynamically generating synthetic nodes ---")
    real_train_labels = graph.y[train_idx] - 1
    real_class_counts = torch.bincount(real_train_labels, minlength=num_classes)

    n_synth_per_class = torch.clamp(
        args.augmentation_target_samples - real_class_counts,
        min=0,
    ).int()

    if args.min_synthetic_per_class > 0:
        positive_mask = n_synth_per_class > 0
        n_synth_per_class[positive_mask] = torch.clamp(
            n_synth_per_class[positive_mask],
            min=args.min_synthetic_per_class,
        )

    synthetic_features_list = []
    synthetic_labels_list = []

    for c in range(num_classes):
        n_synth = n_synth_per_class[c].item()

        if n_synth <= 0:
            continue

        generated_samples = []

        for i in range(0, n_synth, 1024):
            batch_n = min(1024, n_synth - i)
            batch_labels = torch.full((batch_n,), c, device=device, dtype=torch.long)
            generated_samples.append(
                diffusion.p_sample_loop((batch_n, feature_dim), batch_labels)
            )

        synthetic_features_list.append(torch.cat(generated_samples, dim=0))
        synthetic_labels_list.append(
            torch.full((n_synth,), c + 1, device=device, dtype=torch.long)
        )

    if synthetic_features_list:
        synthetic_features = torch.cat(synthetic_features_list, dim=0)
        synthetic_labels = torch.cat(synthetic_labels_list, dim=0)
    else:
        synthetic_features = torch.empty((0, feature_dim), device=device, dtype=graph.x.dtype)
        synthetic_labels = torch.empty((0,), device=device, dtype=graph.y.dtype)

    print("--- Connecting synthetic nodes to same-class real training nodes ---")
    original_num_nodes = len(valid_indices)

    new_edge_index_list = []
    new_edge_weight_list = []

    real_train_mask_bool = torch.zeros(original_num_nodes, dtype=torch.bool, device=device)
    real_train_mask_bool[train_idx] = True

    for c in range(1, num_classes + 1):
        synth_mask = synthetic_labels == c
        real_mask = (graph.y[:original_num_nodes] == c) & real_train_mask_bool

        if real_mask.sum() == 0 or synth_mask.sum() == 0:
            continue

        synth_feat = synthetic_features[synth_mask]
        real_feat = graph.x[:original_num_nodes][real_mask]

        sim = torch.mm(
            F.normalize(synth_feat.float(), dim=1),
            F.normalize(real_feat.float(), dim=1).t(),
        )

        top_k = min(args.synthetic_K_neighbors, real_feat.shape[0])
        top_k_sim, top_k_indices = torch.topk(sim, top_k, dim=1)

        synth_global_indices = torch.nonzero(synth_mask, as_tuple=True)[0] + original_num_nodes
        real_global_indices = torch.nonzero(real_mask, as_tuple=True)[0]

        src = synth_global_indices.repeat_interleave(top_k)
        dst = real_global_indices[top_k_indices].flatten()

        synth_edge_weights = top_k_sim.flatten().clamp(min=0.0) * 0.5

        new_edge_index_list.append(torch.stack([src, dst], dim=0))
        new_edge_index_list.append(torch.stack([dst, src], dim=0))

        new_edge_weight_list.append(synth_edge_weights)
        new_edge_weight_list.append(synth_edge_weights)

    if new_edge_index_list:
        new_edge_index = torch.cat(new_edge_index_list, dim=1)
        new_edge_weight = torch.cat(new_edge_weight_list, dim=0)
    else:
        new_edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
        new_edge_weight = torch.empty((0,), dtype=torch.float, device=device)

    graph.x = torch.cat([graph.x, synthetic_features], dim=0)
    graph.y = torch.cat([graph.y, synthetic_labels], dim=0)
    graph.edge_index = torch.cat([graph.edge_index, new_edge_index], dim=1)
    graph.edge_weight = torch.cat([graph.edge_weight, new_edge_weight], dim=0)

    degrees = torch.zeros(graph.num_nodes, device=device)
    degrees.scatter_add_(0, graph.edge_index[0], torch.ones(graph.edge_index.shape[1], device=device))

    synth_degrees = degrees[original_num_nodes:]

    if len(synth_degrees) > 0 and synth_degrees.min().item() == 0:
        print("Warning: isolated synthetic nodes detected; applying same-class fallback connections.")

        isolated_synth = torch.nonzero(synth_degrees == 0, as_tuple=True)[0] + original_num_nodes

        fallback_edges = []
        fallback_weights = []

        for synth_node in isolated_synth:
            cls = graph.y[synth_node]
            same_class_real = torch.where(
                (graph.y[:original_num_nodes] == cls) & real_train_mask_bool
            )[0]

            if same_class_real.numel() == 0:
                same_class_real = torch.where(graph.y[:original_num_nodes] == cls)[0]

            if same_class_real.numel() == 0:
                continue

            k = min(args.synthetic_K_neighbors, same_class_real.numel())
            rand_pos = torch.randint(0, same_class_real.numel(), (k,), device=device)
            dst = same_class_real[rand_pos]
            src = synth_node.repeat(k)

            fallback_edges.append(torch.stack([src, dst], dim=0))
            fallback_edges.append(torch.stack([dst, src], dim=0))

            w = torch.full((k,), 0.5, dtype=torch.float, device=device)
            fallback_weights.append(w)
            fallback_weights.append(w)

        if fallback_edges:
            graph.edge_index = torch.cat([graph.edge_index, torch.cat(fallback_edges, dim=1)], dim=1)
            graph.edge_weight = torch.cat([graph.edge_weight, torch.cat(fallback_weights, dim=0)], dim=0)

    synthetic_idx = torch.arange(original_num_nodes, graph.num_nodes, device=device)
    train_idx = torch.cat([train_idx, synthetic_idx])

    class_counts = torch.bincount(graph.y[train_idx] - 1, minlength=num_classes)
    alpha = 1.0 / (class_counts.float() + 1e-6)
    alpha = alpha / alpha.sum() * num_classes

    num_pretrain_clusters = min(num_classes * args.k_spec_multiplier, graph.num_nodes)

    model = MultimodalGNN(
        input_dim=graph.num_features,
        hidden_dim=args.hidden_dim,
        output_dim=num_classes,
        dim_mod1=dim_mod1,
        dim_mod2=dim_mod2,
        num_layers=args.num_layers,
        heads=args.heads,
        temperature=args.temperature,
        drop_edge_p=args.drop_edge_p,
        gcl_weight=args.gcl_weight,
        align_weight=args.align_weight,
        dice_weight=args.dice_weight,
        projection_dim=args.projection_dim,
        pretrain_clusters=num_pretrain_clusters,
        focal_gamma=args.focal_gamma,
        alpha=alpha,
        label_smoothing=args.label_smoothing,
    ).to(device)

    train_loader = NeighborLoader(
        graph,
        num_neighbors=[5] * model.num_layers_total,
        batch_size=args.batch_size,
        input_nodes=train_idx,
        shuffle=True,
        num_workers=0,
    )

    print("\n--- Starting spectral clustering-guided pre-training on augmented graph ---")
    affinity = build_precomputed_affinity_from_graph(graph)

    clusters_all_nodes = SpectralClustering(
        n_clusters=num_pretrain_clusters,
        assign_labels="kmeans",
        random_state=args.seed,
        affinity="precomputed",
        n_jobs=-1,
    ).fit_predict(affinity)

    cluster_targets = torch.tensor(clusters_all_nodes, dtype=torch.long, device=device)

    pretrain_idx = torch.arange(graph.num_nodes, device=device)

    pretrain_loader = NeighborLoader(
        graph,
        num_neighbors=[5] * model.num_layers_total,
        batch_size=args.batch_size,
        input_nodes=pretrain_idx,
        shuffle=True,
        num_workers=0,
    )

    optimizer_pre = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scaler_pre = torch.amp.GradScaler(enabled=torch.cuda.is_available())

    for pre_epoch in range(args.pretrain_epochs):
        model.train()

        for batch in tqdm(pretrain_loader, desc=f"Pre-train Epoch {pre_epoch + 1}/{args.pretrain_epochs}", leave=False):
            optimizer_pre.zero_grad()

            batch_n_id = batch.n_id[:batch.batch_size].to(cluster_targets.device)
            batch_clusters = cluster_targets[batch_n_id]

            batch_edge_weight = getattr(batch, "edge_weight", None)

            with torch.amp.autocast(
                device_type="cuda" if torch.cuda.is_available() else "cpu",
                enabled=torch.cuda.is_available(),
            ):
                pre_logits = model.forward_pretrain(batch.x, batch.edge_index, batch_edge_weight)
                pre_loss = F.cross_entropy(pre_logits[:batch.batch_size], batch_clusters)

            scaler_pre.scale(pre_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler_pre.step(optimizer_pre)
            scaler_pre.update()

        torch.cuda.empty_cache()

    del optimizer_pre, scaler_pre, cluster_targets, clusters_all_nodes, affinity
    torch.cuda.empty_cache()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.min_lr,
    )

    scaler = torch.amp.GradScaler(enabled=torch.cuda.is_available())

    val_focal_loss = FocalLoss(
        gamma=args.focal_gamma,
        label_smoothing=args.label_smoothing,
    ).to(device)
    val_dice_loss = DiceLoss().to(device)

    print(f"\n--- Starting main classifier training for {args.epochs} epochs ---")

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    lrs = []
    train_clf_losses = []
    train_contrast_losses = []

    best_val_acc = 0.0
    patience_counter = 0
    best_model_path = os.path.join(log_dir, f"best_model_seed_{args.seed}.pth")

    for epoch in range(args.epochs):
        total_loss, clf_loss, contrast_loss, train_acc = train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
        )

        scheduler.step()

        train_losses.append(total_loss)
        train_clf_losses.append(clf_loss)
        train_contrast_losses.append(contrast_loss)
        train_accs.append(train_acc)
        lrs.append(optimizer.param_groups[0]["lr"])

        if (epoch + 1) % args.val_freq == 0:
            val_acc, val_loss, _, _, _ = evaluate_model(
                model,
                graph,
                val_idx,
                val_focal_loss,
                val_dice_loss,
                dice_weight=args.dice_weight,
                batch_size=args.batch_size,
            )

            val_losses.append(val_loss)
            val_accs.append(val_acc)

            print(
                f"Epoch {epoch + 1}/{args.epochs} | "
                f"LR: {optimizer.param_groups[0]['lr']:.2e} | "
                f"Train Loss: {total_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                torch.save(model.state_dict(), best_model_path)
            else:
                patience_counter += 1

            if patience_counter >= args.patience:
                print(f"--- Early stopping triggered at epoch {epoch + 1} ---")
                break

        torch.cuda.empty_cache()

    print("\n--- Evaluating on test set ---")

    if os.path.exists(best_model_path):
        model.load_state_dict(safe_torch_load(best_model_path, map_location=device))

    test_acc, test_loss, y_pred, y_true, _ = evaluate_model(
        model,
        graph,
        test_idx,
        val_focal_loss,
        val_dice_loss,
        dice_weight=args.dice_weight,
        batch_size=args.batch_size,
    )

    oa, aa, kappa, class_acc = evaluate_metrics(y_true, y_pred)

    print(f"GNN OA: {oa:.4f} | AA: {aa:.4f} | Kappa: {kappa:.4f}")
    for i, acc in enumerate(class_acc):
        print(f"Class {i + 1}: {acc:.4f}")

    final_full_probs_tensor = full_predict_probs(model, graph, batch_size=args.batch_size)
    original_probs = final_full_probs_tensor[:original_num_nodes].cpu().numpy()

    crf_map = apply_dense_crf(
        original_shape,
        num_classes,
        valid_indices,
        original_probs,
        combined_features[:, :3],
    )

    crf_map_flat = crf_map.flatten()
    crf_test_pred = crf_map_flat[valid_indices[test_idx.cpu().numpy()]]

    oa_crf, aa_crf, kappa_crf, class_acc_crf = evaluate_metrics(y_true, crf_test_pred)

    print("\n--- Final Test Set Evaluation Results (GNN + DenseCRF) ---")
    print(
        f"OA: {oa_crf:.4f} ({oa_crf - oa:+.4f}) | "
        f"AA: {aa_crf:.4f} ({aa_crf - aa:+.4f}) | "
        f"Kappa: {kappa_crf:.4f} ({kappa_crf - kappa:+.4f})"
    )

    for i, acc in enumerate(class_acc_crf):
        print(f"CRF Class {i + 1}: {acc:.4f}")

    crf_valid_pred = torch.tensor(crf_map_flat[valid_indices], device=device)
    generate_classification_map(crf_valid_pred, preprocess_info, data_gt, original_shape, log_dir)

    if isinstance(sys.stdout, Logger):
        sys.stdout.close()
        sys.stdout = sys.stdout.terminal

