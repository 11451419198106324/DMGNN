import math

import numpy as np
import pywt
import rasterio
import scipy.io
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.utils import add_self_loops


def adaptive_wavelet_transform(data, wavelet, max_level=3, energy_threshold=0.05, use_high_freq=True):
    h, w, c = data.shape
    wavelet_feats = []

    for i in range(c):
        channel = data[:, :, i]
        best_coeffs = None

        for level in range(1, max_level + 1):
            coeffs = pywt.wavedec2(channel, wavelet, level=level)

            approx_energy = np.sum(np.abs(coeffs[0]) ** 2)
            detail_energy = sum(
                sum(np.sum(np.abs(sub) ** 2) for sub in detail)
                for detail in coeffs[1:]
            )

            total_energy = approx_energy + detail_energy
            if total_energy <= 0:
                total_energy = 1e-8

            best_coeffs = coeffs

            if detail_energy / total_energy < energy_threshold:
                break

        cA = best_coeffs[0]
        cA_tensor = torch.tensor(cA, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        cA_resized = F.interpolate(
            cA_tensor, size=(h, w), mode="bilinear", align_corners=False
        ).squeeze().numpy()

        if use_high_freq and len(best_coeffs) > 1:
            selected_level_detail = best_coeffs[1]
            high_feats = []

            for sub in selected_level_detail:
                sub_tensor = torch.tensor(sub, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                sub_resized = F.interpolate(
                    sub_tensor, size=(h, w), mode="bilinear", align_corners=False
                ).squeeze().numpy()
                high_feats.append(sub_resized)

            high_freq = np.mean(high_feats, axis=0) if high_feats else np.zeros((h, w))
            feat = np.stack([cA_resized.flatten(), high_freq.flatten()], axis=-1)
        else:
            feat = cA_resized.flatten()[:, np.newaxis]

        wavelet_feats.append(feat)

    return np.concatenate(wavelet_feats, axis=-1)


def load_multimodal_data(mat_path, lidar_path, train_global_indices, pca_components=30, wavelet_basis="db4"):
    mat_data = scipy.io.loadmat(mat_path)
    modality1 = mat_data["HSI"]

    if len(modality1.shape) == 3:
        h, w, c1 = modality1.shape
    else:
        h, w = modality1.shape
        c1 = 1
        modality1 = modality1.reshape(h, w, c1)

    with rasterio.open(lidar_path) as src:
        modality2 = src.read()
        modality2 = np.transpose(modality2, (1, 2, 0))

    h2, w2, c2 = modality2.shape

    if h != h2 or w != w2:
        from scipy.ndimage import zoom

        zoom_factors = (h / h2, w / w2, 1)
        modality2 = zoom(modality2, zoom_factors, order=1)

    print(f"Applying PCA (n_components={pca_components}) using training pixels only...")
    modality1_flat = modality1.reshape(h * w, c1)

    pca = PCA(n_components=pca_components)
    train_pixels = modality1_flat[train_global_indices]
    pca.fit(train_pixels)

    modality1_pca = pca.transform(modality1_flat).reshape(h, w, pca_components)
    modality2_flat = modality2.reshape(h * w, modality2.shape[2])

    print(f"Applying adaptive wavelet transform to PCA-HSI and LiDAR (basis={wavelet_basis})...")
    mod1_wavelet = adaptive_wavelet_transform(modality1_pca, wavelet=wavelet_basis)
    mod2_wavelet = adaptive_wavelet_transform(modality2, wavelet=wavelet_basis)

    hsi_features = np.concatenate(
        [modality1_pca.reshape(h * w, pca_components), mod1_wavelet],
        axis=1,
    )
    lidar_features = np.concatenate(
        [modality2_flat, mod2_wavelet],
        axis=1,
    )

    combined_data = np.concatenate([hsi_features, lidar_features], axis=1)

    dim_hsi = hsi_features.shape[1]
    dim_lidar = lidar_features.shape[1]

    return combined_data, (h, w), dim_hsi, dim_lidar


def load_gt_from_mat(gt_path):
    gt_data = scipy.io.loadmat(gt_path)
    return gt_data["gt"]


def normalize_features(x, dim_mod1, train_idx):
    if dim_mod1 >= x.shape[1]:
        dim_mod1 = x.shape[1]

    x_mod1 = x[:, :dim_mod1]
    x_mod2 = x[:, dim_mod1:]

    train_x_mod1 = x_mod1[train_idx]
    mean1 = train_x_mod1.mean(dim=0)
    std1 = train_x_mod1.std(dim=0)
    std1[std1 == 0] = 1.0
    x_mod1 = torch.clamp((x_mod1 - mean1) / (std1 + 1e-8), min=-5.0, max=5.0)

    if x_mod2.shape[1] > 0:
        train_x_mod2 = x_mod2[train_idx]
        mean2 = train_x_mod2.mean(dim=0)
        std2 = train_x_mod2.std(dim=0)
        std2[std2 == 0] = 1.0
        x_mod2 = torch.clamp((x_mod2 - mean2) / (std2 + 1e-8), min=-5.0, max=5.0)
        return torch.cat([x_mod1, x_mod2], dim=1)

    return x_mod1


def get_positional_encoding(x, coords, pe_dim):
    if pe_dim == 0:
        return x

    if pe_dim % 4 != 0:
        raise ValueError("--pe_dim must be divisible by 4 when positional encoding is enabled.")

    d_model = pe_dim // 2
    div_term = torch.exp(
        torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
    ).to(coords.device)

    pos_r = coords[:, 0].unsqueeze(1).float()
    pos_c = coords[:, 1].unsqueeze(1).float()

    pe_row = torch.zeros(coords.shape[0], d_model, device=coords.device)
    pe_col = torch.zeros(coords.shape[0], d_model, device=coords.device)

    pe_row[:, 0::2] = torch.sin(pos_r * div_term)
    pe_row[:, 1::2] = torch.cos(pos_r * div_term)

    pe_col[:, 0::2] = torch.sin(pos_c * div_term)
    pe_col[:, 1::2] = torch.cos(pos_c * div_term)

    pe = torch.cat([pe_row, pe_col], dim=1)
    return torch.cat([x, pe.to(x.dtype)], dim=1)


def preprocess_and_create_graph(data, label, original_shape, train_idx, num_classes, n_neighbors=15, beta=0.4):
    rows, cols = original_shape
    label_flat = label.reshape(rows * cols)

    valid_mask = (label_flat > 0) & (label_flat <= num_classes)
    valid_indices = np.where(valid_mask)[0]

    x_valid = data[valid_indices]
    y_valid = label_flat[valid_indices]
    valid_coords = np.array([[old_idx // cols, old_idx % cols] for old_idx in valid_indices])

    train_idx_np = train_idx.cpu().numpy()

    scaler_feat = StandardScaler()
    scaler_pos = StandardScaler()

    scaler_feat.fit(x_valid[train_idx_np])
    scaler_pos.fit(valid_coords[train_idx_np])

    x_valid_norm = scaler_feat.transform(x_valid)
    valid_coords_norm = scaler_pos.transform(valid_coords)

    combined_features_for_graph = np.concatenate(
        [(1.0 - beta) * x_valid_norm, beta * valid_coords_norm],
        axis=1,
    )

    print(f"Constructing symmetric spectral-spatial K-NN graph (k={n_neighbors}, beta={beta})...")
    adj_matrix = kneighbors_graph(
        combined_features_for_graph,
        n_neighbors=n_neighbors,
        mode="distance",
        metric="minkowski",
        p=2,
        include_self=False,
        n_jobs=-1,
    )

    adj_matrix = adj_matrix.maximum(adj_matrix.T)
    adj_coo = adj_matrix.tocoo()

    distances = adj_coo.data
    sigma = np.mean(distances) if np.mean(distances) > 0 else 1.0
    weights = np.exp(-(distances ** 2) / (2.0 * sigma ** 2))

    edge_index = torch.tensor(np.array([adj_coo.row, adj_coo.col]), dtype=torch.long)
    edge_weight = torch.tensor(weights, dtype=torch.float)

    x_tensor = torch.tensor(x_valid, dtype=torch.float)
    y_tensor = torch.tensor(y_valid, dtype=torch.long)

    edge_index, edge_weight = add_self_loops(
        edge_index,
        edge_attr=edge_weight,
        fill_value=1.0,
        num_nodes=x_valid.shape[0],
    )

    graph = Data(x=x_tensor, edge_index=edge_index, edge_weight=edge_weight, y=y_tensor)
    graph.pos = torch.tensor(valid_coords, dtype=torch.float)

    preprocess_info = {
        "original_shape": original_shape,
        "valid_indices": valid_indices,
        "valid_mask": valid_mask,
    }

    return graph, preprocess_info


def split_data_by_sample_count_v2(labels, n_samples_per_class, n_samples_per_class_val):
    train_indices, val_indices, test_indices = [], [], []
    unique_classes = torch.unique(labels)

    for c in unique_classes:
        class_indices = torch.where(labels == c)[0]
        n_class_samples = len(class_indices)

        perm = torch.randperm(n_class_samples)
        shuffled_class_indices = class_indices[perm]

        if n_class_samples < 3:
            train_indices.append(shuffled_class_indices)
            continue

        if n_class_samples < n_samples_per_class + n_samples_per_class_val:
            n_train = max(1, int(n_class_samples * 0.5))
            n_val = max(1, int(n_class_samples * 0.2))

            train_indices.append(shuffled_class_indices[:n_train])
            val_indices.append(shuffled_class_indices[n_train:n_train + n_val])

            if n_train + n_val < n_class_samples:
                test_indices.append(shuffled_class_indices[n_train + n_val:])
        else:
            n_train = n_samples_per_class
            n_val = n_samples_per_class_val

            train_indices.append(shuffled_class_indices[:n_train])
            val_indices.append(shuffled_class_indices[n_train:n_train + n_val])
            test_indices.append(shuffled_class_indices[n_train + n_val:])

    train_idx = torch.cat(train_indices)
    val_idx = torch.cat(val_indices)
    test_idx = torch.cat(test_indices)

    return train_idx, val_idx, test_idx

