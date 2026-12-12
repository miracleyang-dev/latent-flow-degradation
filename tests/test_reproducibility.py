import copy
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from latentbench.reproducibility import (
    cache_key, config_hash, environment_metadata, load_checkpoint, rng_state, save_checkpoint,
)

CONFIG = {"seed": 24, "batch_size": 4, "lr": 0.005, "ema_decay": 0.92, "loss": "element_mean"}


def test_canonical_config_and_cache_dimensions():
    first = {"dtype": torch.float64, "nested": {"path": Path("input") / "train", "shape": (2, 5)}}
    second = {"nested": {"shape": [2, 5], "path": "input/train"}, "dtype": "torch.float64"}
    assert config_hash(first) == config_hash(second)
    with pytest.raises(ValueError):
        config_hash({"scale": float("nan")})
    original = dict(ae_hash="encoder_1", split="train", transform={"center": True}, scaling=0.9, dtype=torch.float64)
    alternatives = dict(ae_hash="encoder_2", split="validation", transform={"center": False}, scaling=1.0, dtype=torch.float32)
    keys = {cache_key(**original)}
    for key, value in alternatives.items():
        keys.add(cache_key(**{**original, key: value}))
    assert len(keys) == 6


def test_metadata_without_git(tmp_path):
    metadata = environment_metadata(tmp_path)
    assert metadata["hardware"]["device"] == "cpu"
    assert metadata["python"] and metadata["torch"] == str(torch.__version__)
    assert set(metadata["git"]) == {"commit", "dirty"}


def make_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, 5), nn.Tanh(), nn.Dropout(0.2), nn.Linear(5, 2)).double()
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.9)
    return dict(model=model, ema=ema, optimizer=optimizer, scheduler=scheduler)


def start_data():
    return {"index": 0, "order": torch.randperm(23), "epoch": 0}


def advance(run, data, step, stop):
    dataset = torch.linspace(-1, 1, 46, dtype=torch.float64).reshape(23, 2)
    history = []
    while step < stop:
        if data["index"] == len(dataset):
            data.update(index=0, order=torch.randperm(len(dataset)), epoch=data["epoch"] + 1)
        end = min(data["index"] + CONFIG["batch_size"], len(dataset))
        indices = data["order"][data["index"]:end]
        history.append(indices.tolist())
        data["index"] = end
        features = dataset[indices]
        targets = features.flip(-1) + 0.05 * (random.gauss(0, 1) + np.random.normal())
        run["optimizer"].zero_grad(set_to_none=True)
        loss = (run["model"](features) - targets).square().mean()
        loss.backward()
        run["optimizer"].step()
        run["scheduler"].step()
        with torch.no_grad():
            for average, parameter in zip(run["ema"].parameters(), run["model"].parameters()):
                average.lerp_(parameter, 1 - CONFIG["ema_decay"])
        step += 1
    return step, history


def assert_exact(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert actual.dtype == expected.dtype and torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_exact(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for left, right in zip(actual, expected):
            assert_exact(left, right)
    else:
        assert actual == expected


def test_interrupted_resume_is_exact(tmp_path, record_property):
    full = make_run(CONFIG["seed"])
    expected_data = start_data()
    expected_step, history = advance(full, expected_data, 0, 25)
    expected_rng = rng_state()
    interrupted = make_run(CONFIG["seed"])
    data = start_data()
    step, head = advance(interrupted, data, 0, 7)
    checkpoint = tmp_path / "step_7.pt"
    save_checkpoint(checkpoint, config=CONFIG, data_state=data, global_step=step, **interrupted)
    resumed = make_run(608)
    loaded_step, loaded_data = load_checkpoint(checkpoint, config=CONFIG, **resumed)
    assert loaded_step == step == 7
    assert_exact(loaded_data, data)
    final_step, tail = advance(resumed, loaded_data, loaded_step, 25)
    assert final_step == expected_step == 25 and head + tail == history
    for part in ("model", "ema", "optimizer", "scheduler"):
        assert_exact(resumed[part].state_dict(), full[part].state_dict())
    assert_exact(loaded_data, expected_data)
    assert_exact(rng_state(), expected_rng)
    record_property("resume", {
        "config_hash": config_hash(CONFIG), "interrupt_step": loaded_step, "final_step": final_step,
        "exact": ["model", "ema", "optimizer", "scheduler", "data_order", "data_index", "global_step",
                  "python_rng", "numpy_rng", "torch_cpu_rng"],
    })


def test_incompatible_resume_fails_before_mutating_model(tmp_path):
    checkpoint = tmp_path / "reject.pt"
    source = make_run(42)
    save_checkpoint(checkpoint, config=CONFIG, data_state=start_data(), global_step=0, **source)
    target = make_run(43)
    before = copy.deepcopy(target["model"].state_dict())
    with pytest.raises(ValueError, match="config hash"):
        load_checkpoint(checkpoint, config={**CONFIG, "lr": 0.03}, **target)
    payload = torch.load(checkpoint, weights_only=True)
    del payload["rng"]["numpy"]
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="RNG"):
        load_checkpoint(checkpoint, config=CONFIG, **target)
    assert_exact(target["model"].state_dict(), before)
