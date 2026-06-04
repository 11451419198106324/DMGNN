import numpy as np
import torch
from sklearn.metrics import accuracy_score
from tqdm import tqdm

from .constants import device


def train_epoch(model, loader, optimizer, scaler):
    model.train()

    total_loss = 0.0
    clf_loss_total = 0.0
    contrast_loss_total = 0.0
    train_acc_total = 0.0
    num_batches = 0

    pbar = tqdm(loader, desc="Train Epoch", leave=False)

    for batch in pbar:
        optimizer.zero_grad()

        batch_size = batch.batch_size
        local_train_idx = torch.arange(batch_size, device=device)
        batch_edge_weight = getattr(batch, "edge_weight", None)

        tl, cl, conl, out_aug_target = model.compute_losses(
            batch.x,
            batch.edge_index,
            batch_edge_weight,
            batch.y,
            local_train_idx,
            scaler,
        )

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += tl
        clf_loss_total += cl
        contrast_loss_total += conl

        pred = out_aug_target.argmax(dim=1)
        y_true_mapped = batch.y[:batch_size].cpu().numpy() - 1

        train_acc_total += accuracy_score(y_true_mapped, pred.cpu().numpy())
        num_batches += 1

        pbar.set_postfix({"Loss": f"{total_loss / num_batches:.3f}"})

    if num_batches == 0:
        return 0, 0, 0, 0

    return (
        total_loss / num_batches,
        clf_loss_total / num_batches,
        contrast_loss_total / num_batches,
        train_acc_total / num_batches,
    )

