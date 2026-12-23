import argparse
from pathlib import Path

import torch

from latentbench.latent_cache import extract_latents


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ae-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    extract_latents(args.ae_dir, device)
    print(args.ae_dir / "latent_cache.json")


if __name__ == "__main__":
    main()
