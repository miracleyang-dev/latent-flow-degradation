import argparse
from pathlib import Path

import torch

from latentbench.data import read_config
from latentbench.flow_trainer import train_flow


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--ae-dir", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    train_flow(args.ae_dir, read_config(args.config), args.seed, device,
               resume=args.resume, stop_after=args.stop_after)
    print(args.ae_dir / f"fm_{args.seed}" / "fm_summary.json")


if __name__ == "__main__":
    main()
