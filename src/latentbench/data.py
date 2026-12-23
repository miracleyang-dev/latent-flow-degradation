import hashlib
import json
import random
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import yaml
from torch import Tensor

from .reproducibility import config_hash


class Split(NamedTuple):
    images: Tensor
    labels: Tensor
    digest: str


def read_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(payload + "\n", encoding="utf-8")
    temporary.replace(path)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_indices(seed: int, synthetic: bool = False) -> dict[str, Tensor]:
    train, val, test = (40, 20, 20) if synthetic else (45000, 5000, 10000)
    order = torch.randperm(train + val, generator=torch.Generator().manual_seed(seed))
    return {"train": order[:train], "val": order[train:], "test": torch.arange(test)}


def get_split(config: dict, split: str) -> Split:
    name = config["name"]
    synthetic = name == "synthetic"
    seed = config["split_seed"]
    indices = split_indices(seed, synthetic)[split]
    training_pool = split != "test"
    if synthetic:
        count = 60 if training_pool else 20
        generator = torch.Generator().manual_seed(seed + int(not training_pool))
        images = torch.randint(256, (count, 3, 32, 32), dtype=torch.uint8, generator=generator)
        labels = torch.arange(count) % 10
    elif name == "cifar10":
        from torchvision.datasets import CIFAR10

        dataset = CIFAR10(config["root"], train=training_pool, download=config.get("download", False))
        images = torch.from_numpy(dataset.data).permute(0, 3, 1, 2)
        labels = torch.tensor(dataset.targets)
    else:
        raise ValueError("data.name must be cifar10 or synthetic")
    digest = config_hash({"dataset": name, "split": split, "seed": seed, "indices": indices.tolist()})
    return Split(images[indices].contiguous(), labels[indices], digest)


def normalize(images: Tensor, device: torch.device) -> Tensor:
    return images.to(device=device, dtype=torch.float32).div_(127.5).sub_(1)


def quantize(images: Tensor) -> Tensor:
    return ((images.clamp(-1, 1) + 1) * 127.5).round().to(device="cpu", dtype=torch.uint8)


def next_batch(cursor: dict, size: int, batch_size: int) -> Tensor:
    if not 0 < batch_size <= size:
        raise ValueError("batch size must fit training split")
    if cursor["index"] + batch_size > size:
        cursor.update(index=0, order=torch.randperm(size), epoch=cursor["epoch"] + 1)
    start = cursor["index"]
    cursor["index"] += batch_size
    return cursor["order"][start:cursor["index"]]


def training_cursor(size: int) -> dict:
    return {"index": 0, "epoch": 0, "order": torch.randperm(size)}
