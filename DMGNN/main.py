import argparse
import logging
import sys
import warnings

import rasterio

from dmgnn.pipeline import main
from dmgnn.utils import Logger


def build_parser():
    parser = argparse.ArgumentParser(description="DMGNN for Trento HSI-LiDAR Classification")

    parser.add_argument("--mat_path", type=str, default="Trento.mat")
    parser.add_argument("--lidar_path", type=str, default="Trento_LiDAR.tif")
    parser.add_argument("--gt_path", type=str, default="Trento_gt.mat")
    parser.add_argument("--num_classes", type=int, default=6)

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--pca_components", type=int, default=30)
    parser.add_argument("--wavelet_basis", type=str, default="db4")

    parser.add_argument("--n_neighbors", type=int, default=15)
    parser.add_argument("--beta", type=float, default=0.4)

    parser.add_argument("--n_samples_train", type=int, default=80)
    parser.add_argument("--n_samples_val", type=int, default=80)

    parser.add_argument("--pe_dim", type=int, default=0)

    parser.add_argument("--diffusion_epochs", type=int, default=300)
    parser.add_argument("--diffusion_lr", type=float, default=1e-4)
    parser.add_argument("--diffusion_T", type=int, default=500)
    parser.add_argument("--diffusion_batch_size", type=int, default=64)
    parser.add_argument("--augmentation_target_samples", type=int, default=500)
    parser.add_argument("--min_synthetic_per_class", type=int, default=0)
    parser.add_argument("--synthetic_K_neighbors", type=int, default=3)

    parser.add_argument("--diffusion_hidden_dim", type=int, default=256)
    parser.add_argument("--diffusion_res_blocks", type=int, default=6)
    parser.add_argument("--diffusion_model_path", type=str, default="diffusion_model_best.pth")
    parser.add_argument("--force_train_diffusion", action="store_true")
    parser.add_argument("--diffusion_patience", type=int, default=20)
    parser.add_argument("--diffusion_input_noise", type=float, default=0.0)

    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--projection_dim", type=int, default=128)

    parser.add_argument("--pretrain_epochs", type=int, default=40)
    parser.add_argument("--k_spec_multiplier", type=int, default=3)

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=64)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--val_freq", type=int, default=1)

    parser.add_argument("--drop_edge_p", type=float, default=0.4)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--gcl_weight", type=float, default=0.1)
    parser.add_argument("--align_weight", type=float, default=0.5)
    parser.add_argument("--dice_weight", type=float, default=0.3)
    parser.add_argument("--focal_gamma", type=float, default=4.0)
    parser.add_argument("--label_smoothing", type=float, default=0.0)

    return parser


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
    warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

    args = build_parser().parse_args()
    original_stdout = sys.stdout

    try:
        main(args)
    except Exception as e:
        print("\n--- AN ERROR OCCURRED ---")
        logging.exception(e)
    finally:
        if isinstance(sys.stdout, Logger):
            sys.stdout.close()
            sys.stdout = original_stdout

