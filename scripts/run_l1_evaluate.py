import argparse
from pathlib import Path

import torch

from latentbench.data import read_config
from latentbench.l1_eval import BUDGETS, evaluate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--ae-dir", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--budget", choices=BUDGETS)
    parser.add_argument("--sample-seed", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    run = evaluate(args.ae_dir, read_config(args.config), args.seed, device,
                   budget=args.budget, sample_seed=args.sample_seed)
    options = run["options"]
    print(args.ae_dir / f"fm_{args.seed}" / f"eval_{options['budget']}_{options['sample_seed']}.json")


if __name__ == "__main__":
    main()
