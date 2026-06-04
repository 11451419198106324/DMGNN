import os

import matplotlib
import numpy as np
import pydensecrf.densecrf as dcrf
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from matplotlib.colors import ListedColormap
from pydensecrf.utils import unary_from_softmax
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from torch_geometric.loader import NeighborLoader
from tqdm import tqdm

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from .constants import palette


@torch.no_grad()
def evaluate_model(model, graph, idx, criterion_focal, criterion_dice, dice_weight=0.3, batch_size=64):
    model.eval()

    loader = NeighborLoader(
        graph,
        num_neighbors=[5] * model.num_layers_total,
        batch_size=batch_size,
        input_nodes=idx,
        shuffle=False,
        num_workers=0,
    )

    total_focal = 0.0
    total_dice = 0.0
    y_true_list = []
    y_pred_list = []
    num_samples = 0

    for batch in loader:
        out, _ = model(batch.x, batch.edge_index, getattr(batch, "edge_weight", None))

        out_target = out[:batch.batch_size]
        y_target = batch.y[:batch.batch_size] - 1

        pred = out_target.argmax(dim=1)

        total_focal += criterion_focal(out_target, y_target).item() * batch.batch_size
        total_dice += criterion_dice(out_target, y_target).item() * batch.batch_size
        num_samples += batch.batch_size

        y_true_list.append(y_target.cpu())
        y_pred_list.append(pred.cpu())

        del out, out_target, pred
        torch.cuda.empty_cache()

    if num_samples == 0:
        return 0, 0, np.array([]), np.array([]), torch.tensor([])

    y_true_np = torch.cat(y_true_list).numpy()
    y_pred_np = torch.cat(y_pred_list).numpy()

    acc = accuracy_score(y_true_np, y_pred_np)
    val_loss = (total_focal / num_samples) + dice_weight * (total_dice / num_samples)

    return acc, val_loss, y_pred_np, y_true_np, torch.cat(y_pred_list)


@torch.no_grad()
def full_predict_probs(model, graph, batch_size=64):
    model.eval()

    idx = torch.arange(graph.num_nodes, device=graph.x.device)

    loader = NeighborLoader(
        graph,
        num_neighbors=[5] * model.num_layers_total,
        batch_size=batch_size,
        input_nodes=idx,
        shuffle=False,
        num_workers=0,
    )

    probs_list = []
    pbar = tqdm(loader, desc="Extracting Probabilities", leave=False)

    for batch in pbar:
        out, _ = model(batch.x, batch.edge_index, getattr(batch, "edge_weight", None))
        out_target = out[:batch.batch_size]
        probs_list.append(F.softmax(out_target, dim=1).cpu())

        del out, out_target
        torch.cuda.empty_cache()

    return torch.cat(probs_list, dim=0).to(graph.x.device)


def build_precomputed_affinity_from_graph(graph):
    edge_index = graph.edge_index.detach().cpu().numpy()

    if getattr(graph, "edge_weight", None) is not None:
        edge_weight = graph.edge_weight.detach().cpu().numpy()
    else:
        edge_weight = np.ones(edge_index.shape[1], dtype=np.float32)

    edge_weight = np.maximum(edge_weight, 0.0)

    affinity = sp.coo_matrix(
        (edge_weight, (edge_index[0], edge_index[1])),
        shape=(graph.num_nodes, graph.num_nodes),
    ).tocsr()

    affinity = affinity.maximum(affinity.T)
    affinity.setdiag(1.0)
    affinity.eliminate_zeros()

    return affinity


def apply_dense_crf(original_shape, num_classes, valid_indices, valid_probs, reference_img):
    print("\n--- Applying DenseCRF Post-processing ---")

    H, W = original_shape

    full_probs = np.ones((H * W, num_classes), dtype=np.float32) / num_classes
    full_probs[valid_indices] = valid_probs

    U = unary_from_softmax(full_probs.T.copy())

    d = dcrf.DenseCRF2D(W, H, num_classes)
    d.setUnaryEnergy(U)

    d.addPairwiseGaussian(
        sxy=(3, 3),
        compat=3,
        kernel=dcrf.DIAG_KERNEL,
        normalization=dcrf.NORMALIZE_SYMMETRIC,
    )

    ref_img = reference_img.reshape(H, W, -1)

    if ref_img.shape[2] >= 3:
        ref_img = ref_img[:, :, :3]
    else:
        ref_img = np.tile(ref_img[:, :, :1], (1, 1, 3))

    ref_img = ((ref_img - ref_img.min()) / (ref_img.max() - ref_img.min() + 1e-8) * 255).astype(np.uint8)
    ref_img = np.ascontiguousarray(ref_img)

    d.addPairwiseBilateral(
        sxy=(5, 5),
        srgb=(12, 12, 12),
        rgbim=ref_img,
        compat=4,
        kernel=dcrf.DIAG_KERNEL,
        normalization=dcrf.NORMALIZE_SYMMETRIC,
    )

    Q = d.inference(5)
    return np.argmax(Q, axis=0).reshape((H, W))


def evaluate_metrics(y_true, y_pred):
    oa = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    class_sum = np.sum(cm, axis=1)
    class_acc = np.zeros_like(class_sum, dtype=float)

    non_zero_sum_indices = np.where(class_sum > 0)[0]
    safe_class_sum = class_sum[non_zero_sum_indices]
    safe_class_sum[safe_class_sum == 0] = 1

    class_acc[non_zero_sum_indices] = cm.diagonal()[non_zero_sum_indices] / safe_class_sum

    aa = np.mean(class_acc[non_zero_sum_indices])
    kappa = cohen_kappa_score(y_true, y_pred)

    return oa, aa, kappa, class_acc


def generate_classification_map(pred, preprocess_info, original_gt, original_shape, log_dir):
    rows, cols = original_shape
    class_map = np.zeros(rows * cols, dtype=np.int32)

    valid_indices = preprocess_info["valid_indices"]
    class_map[valid_indices] = pred.cpu().numpy() + 1
    class_map = class_map.reshape(original_shape)

    cmap = ListedColormap(palette)

    plt.figure(figsize=(12, 10))
    img = plt.imshow(
        class_map,
        cmap=cmap,
        vmin=0,
        vmax=len(palette) - 1,
        interpolation="nearest",
    )

    plt.colorbar(img, label="Class", ticks=np.arange(len(palette)))
    plt.title("Trento Dataset Classification Result")
    plt.axis("off")
    plt.tight_layout()

    save_path = os.path.join(log_dir, "trento_classification_map_crf.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.show()

    return class_map

