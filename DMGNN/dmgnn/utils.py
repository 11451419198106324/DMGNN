import json
import os
import random
import sys

import numpy as np
import torch


class Logger(object):
    def __init__(self, filepath, mode="a"):
        self.terminal = sys.stdout
        self.logfile = open(filepath, mode, encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.logfile.write(message)

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()

    def close(self):
        if not self.logfile.closed:
            self.logfile.close()

    def __del__(self):
        self.close()


def setup_logging(args):
    exp_name = (
        f"seed{args.seed}_beta{args.beta}_gcl{args.gcl_weight}_"
        f"dice{args.dice_weight}_aug{args.augmentation_target_samples}_"
        f"lr{args.lr}_patience{args.patience}"
    )
    log_dir = os.path.join("experiments", exp_name)
    os.makedirs(log_dir, exist_ok=True)

    log_file_path = os.path.join(log_dir, "run.log")
    sys.stdout = Logger(log_file_path, mode="w")
    print(f"Logging experiment to directory: {log_dir}")

    config_path = os.path.join(log_dir, "config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=4, sort_keys=True)

    return log_dir


def safe_torch_load(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Global seed set to {seed}")

