# DMGNN

DMGNN for Trento HSI-LiDAR classification.

## Project Structure

```text
DMGNN/
  main.py              # command-line entry point
  requirements.txt     # Python dependencies
  dmgnn/
    constants.py       # device and color palette
    data.py            # data loading, PCA, wavelet features, graph construction
    diffusion.py       # class-conditional diffusion model
    models.py          # GNN, losses, and contrastive heads
    train.py           # training loop
    evaluate.py        # evaluation, DenseCRF, classification map
    pipeline.py        # end-to-end experiment pipeline
```

## Data

By default, place these files in the project root:

```text
Trento.mat
Trento_LiDAR.tif
Trento_gt.mat
```

You can also pass custom paths:

```bash
python main.py --mat_path path/to/Trento.mat --lidar_path path/to/Trento_LiDAR.tif --gt_path path/to/Trento_gt.mat
```

## Run

```bash
pip install -r requirements.txt
python main.py
```

Experiment logs, configs, checkpoints, and result maps are written under `experiments/`.

