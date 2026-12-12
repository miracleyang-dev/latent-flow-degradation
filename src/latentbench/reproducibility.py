import hashlib
import json
import platform
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .accounting import hardware_info


def _normalize(value: Any) -> Any:
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("config keys must be strings")
        return {key: _normalize(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_normalize(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, torch.dtype):
        return str(value)
    return value


def config_hash(config: dict) -> str:
    payload = json.dumps(
        _normalize(config), allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def cache_key(*, ae_hash: str, split: str, transform: dict, scaling: float, dtype: torch.dtype) -> str:
    return config_hash({
        "ae_hash": ae_hash, "split": split, "transform": transform, "scaling": scaling, "dtype": dtype
    })


def environment_metadata(root: Path) -> dict:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(root), *args], stderr=subprocess.DEVNULL, text=True, timeout=5
        ).strip()

    try:
        revision = {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        revision = {"commit": None, "dirty": None}
    return {
        "python": platform.python_version(), "platform": platform.platform(), "torch": str(torch.__version__),
        "numpy": np.__version__, "hardware": hardware_info(), "git": revision,
    }


def rng_state() -> dict:
    algorithm, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached),
        "torch": torch.get_rng_state(),
    }


def _restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch"])


def save_checkpoint(
    path: Path, *, config: dict, model: nn.Module, ema: nn.Module, optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler, data_state: dict, global_step: int,
) -> None:
    if type(global_step) is not int or global_step < 0 or "index" not in data_state:
        raise ValueError("a nonnegative global_step and data index are required")
    snapshot = {
        "schema": 1, "config_hash": config_hash(config), "global_step": global_step,
        "model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "data": data_state, "rng": rng_state(),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(snapshot, temporary)
    temporary.replace(path)


def load_checkpoint(
    path: Path, *, config: dict, model: nn.Module, ema: nn.Module, optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
) -> tuple[int, dict]:
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    required = {"model", "ema", "optimizer", "scheduler", "data", "global_step", "rng"}
    if not isinstance(snapshot, dict) or snapshot.get("schema") != 1 or not required.issubset(snapshot):
        raise ValueError("incomplete or unsupported checkpoint")
    if snapshot.get("config_hash") != config_hash(config):
        raise ValueError("checkpoint config hash mismatch")
    step = snapshot["global_step"]
    if type(step) is not int or step < 0 or "index" not in snapshot["data"]:
        raise ValueError("invalid checkpoint step or data state")
    if not {"python", "numpy", "torch"}.issubset(snapshot["rng"]):
        raise ValueError("incomplete checkpoint RNG state")
    model.load_state_dict(snapshot["model"], strict=True)
    ema.load_state_dict(snapshot["ema"], strict=True)
    optimizer.load_state_dict(snapshot["optimizer"])
    scheduler.load_state_dict(snapshot["scheduler"])
    _restore_rng(snapshot["rng"])
    return step, snapshot["data"]
