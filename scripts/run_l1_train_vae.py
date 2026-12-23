import argparse
from pathlib import Path

import torch

from latentbench.data import read_config
from latentbench.vae import train_vae


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    train_vae(read_config(args.config), args.output, device)
    print(args.output / "ae_summary.json")


if __name__ == "__main__":
    main()
