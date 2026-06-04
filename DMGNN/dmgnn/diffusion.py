import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from .constants import device


class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout_p=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout_p),
            nn.Linear(dim, dim),
        )
        self.norm_skip = nn.BatchNorm1d(dim)
        self.silu_skip = nn.SiLU()

    def forward(self, x):
        return self.silu_skip(self.norm_skip(self.net(x) + x))


class DenoiseResNetMLP(nn.Module):
    def __init__(self, feature_dim, num_classes, time_emb_dim=64, hidden_dim=256, num_res_blocks=4):
        super().__init__()
        self.feature_dim = feature_dim
        self.time_embedding = nn.Embedding(1000, time_emb_dim)
        self.class_embedding = nn.Embedding(num_classes, time_emb_dim)

        self.initial_projection = nn.Sequential(
            nn.Linear(feature_dim + 2 * time_emb_dim, hidden_dim),
            nn.SiLU(),
        )

        self.residual_blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim, dropout_p=0.1) for _ in range(num_res_blocks)]
        )

        self.final_projection = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, x_t, t, c):
        t_emb = self.time_embedding(t)
        c_emb = self.class_embedding(c)
        x = torch.cat([x_t, t_emb, c_emb], dim=1)
        x = self.initial_projection(x)

        for block in self.residual_blocks:
            x = block(x)

        return self.final_projection(x)


class DenoisingDiffusion:
    def __init__(self, denoise_model, T, feature_dim):
        self.model = denoise_model
        self.T = T
        self.feature_dim = feature_dim

        self.betas = torch.linspace(1e-4, 0.02, T, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    def _extract(self, a, t, x_shape):
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    def q_sample(self, x_0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_alphas_cumprod_t = self._extract(torch.sqrt(self.alphas_cumprod), t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(torch.sqrt(1.0 - self.alphas_cumprod), t, x_0.shape)

        return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise

    @torch.no_grad()
    def p_sample(self, x_t, t, c):
        t_tensor = torch.full((x_t.shape[0],), t, device=device, dtype=torch.long)

        betas_t = self._extract(self.betas, t_tensor, x_t.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            torch.sqrt(1.0 - self.alphas_cumprod), t_tensor, x_t.shape
        )
        sqrt_recip_alphas_t = self._extract(torch.sqrt(1.0 / self.alphas), t_tensor, x_t.shape)

        predicted_noise = self.model(x_t, t_tensor, c)
        model_mean = sqrt_recip_alphas_t * (
            x_t - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
        )

        if t == 0:
            return model_mean

        posterior_variance_t = self._extract(self.betas, t_tensor, x_t.shape)
        noise = torch.randn_like(x_t)
        return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def p_sample_loop(self, shape, labels):
        self.model.eval()
        x = torch.randn(shape, device=device)

        for i in tqdm(reversed(range(0, self.T)), desc="Diffusion Sampling", total=self.T, leave=False):
            x = self.p_sample(x, i, labels)

        return x

    def loss(self, x_0, c, noise=None):
        if noise is None:
            noise = torch.randn_like(x_0)

        t = torch.randint(0, self.T, (x_0.shape[0],), device=device, dtype=torch.long)
        x_t = self.q_sample(x_0, t, noise)

        with torch.amp.autocast(
            device_type="cuda" if torch.cuda.is_available() else "cpu",
            enabled=torch.cuda.is_available(),
        ):
            predicted_noise = self.model(x_t, t, c)
            loss = F.mse_loss(noise, predicted_noise)

        return loss

