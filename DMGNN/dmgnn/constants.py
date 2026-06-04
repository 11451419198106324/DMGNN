import numpy as np
import torch


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

palette = np.array([
    [0, 0, 0],
    [0, 255, 0],
    [0, 0, 255],
    [189, 183, 107],
    [139, 69, 19],
    [255, 255, 0],
    [255, 0, 0],
]) / 255.0

