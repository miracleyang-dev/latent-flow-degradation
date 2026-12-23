import copy
import json
import shutil
from pathlib import Path

import pytest
import torch

from latentbench.accounting import EvaluationContext
from latentbench.data import get_split, read_config, split_indices
from latentbench.flow_trainer import flow_pair, train_flow
from latentbench.l1_eval import BUDGETS, NFES, FeatureProtocol, evaluate, sample_budget
from latentbench.latent_cache import extract_latents, load_cache
from latentbench.vae import kl_elements, latent_statistics, train_vae

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CPU = torch.device("cpu")


def test_class_conditional_without_cfg_and_packed_cfg():
    state = torch.ones(2, 4, 8, 8)
    time = state.new_tensor(0.25)
    single = EvaluationContext(lambda position, instant: position * instant, is_conditional=True)
    single.velocity(state, time)
    ledger = single.ledger
    assert ledger.conditional_evals == ledger.model_calls == ledger.sample_forward_equivalents == 1
    assert not ledger.unconditional_evals
    guided = EvaluationContext(lambda position, instant, mask: position, cfg_scale=2, packed=True, is_conditional=True)
    guided.velocity(state, time)
    costs = guided.ledger
    assert costs.conditional_evals == costs.unconditional_evals == costs.model_calls == 1
    assert costs.sample_forward_equivalents == 2


def test_controlled_pair_and_split():
    low, high = [read_config(CONFIGS / f"l1_cifar10_ae_{level}_kl.yaml") for level in ("low", "high")]
    assert low["ae"].pop("beta_kl") == 1e-4 and high["ae"].pop("beta_kl") == 1e-2
    assert low == high and low["ae"]["f"] == low["ae"]["channels"] == 4
    options = read_config(CONFIGS / "l1_cifar10_fm_base.yaml")
    assert options["fm"]["seeds"] == [101, 202, 303] and options["fm"]["bf16"]
    assert BUDGETS == {"smoke": 16, "screen_10k": 10000, "confirm_50k": 50000}
    splits = split_indices(low["data"]["split_seed"])
    assert [len(values) for values in splits.values()] == [45000, 5000, 10000]
    assert torch.cat([splits["train"], splits["val"]]).unique().numel() == 50000
    assert torch.equal(splits["train"], split_indices(low["data"]["split_seed"])["train"])


def test_interpolation_kl_and_scale_toggle():
    data = torch.arange(48, dtype=torch.float32).view(3, 2, 2, 4)
    noise = -data
    times = torch.tensor([0.0, 0.25, 1.0])
    state, target = flow_pair(data, noise, times)
    assert torch.equal(state, torch.stack((data[0], 0.5 * data[1], noise[2])))
    assert torch.equal(target, noise - data)
    assert torch.equal(kl_elements(data, torch.zeros_like(data)), data.square() / 2)
    means = data[:, :, :, :2]
    stats = latent_statistics(means, torch.zeros_like(means), False)
    assert stats["latent_scale"] == stats["posterior_variance"]["mean"] == 1
    assert stats["kl_total"] == pytest.approx(stats["kl_per_dim"] * 8)


def assert_identical(first, second):
    if torch.is_tensor(first):
        assert torch.equal(first, second)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            assert_identical(first[key], second[key])
    elif isinstance(first, (tuple, list)):
        assert len(first) == len(second)
        for left, right in zip(first, second):
            assert_identical(left, right)
    else:
        assert first == second


def test_l1_end_to_end_and_exact_resume(tmp_path):
    config = read_config(CONFIGS / "l1_smoke.yaml")
    run = tmp_path / "smoke"
    summary = train_vae(config, run, CPU)
    assert summary["N_token"] == 64 and summary["d_z"] == 256 and summary["C_over_f2"] == 0.25
    assert summary["kl_total"] == pytest.approx(256 * summary["kl_per_dim"])
    assert summary["rfid"]["test"]["rfid"] is None and summary["rfid"]["val"]["l1"] > 0
    assert len(summary["covariance_eigenvalues"]) == 256 and 1 <= summary["effective_rank"] <= 40
    assert summary["radial_energy"]["high"] + summary["radial_energy"]["low"] == pytest.approx(1)
    manifest = extract_latents(run, CPU)
    cache = load_cache(run, summary)
    assert manifest["shape"] == [40, 4, 8, 8]
    assert cache["latents"].std(correction=0).item() == pytest.approx(1.0, abs=1e-5)
    with pytest.raises(ValueError, match="cache key"):
        load_cache(run, {**summary, "latent_scale": summary["latent_scale"] * 2})
    control = tmp_path / "continuous"
    shutil.copytree(run, control)
    train_flow(control, config, 101, CPU)
    train_flow(run, config, 101, CPU, stop_after=3)
    with pytest.raises(ValueError, match="fixed final"):
        evaluate(run, config, 101, CPU)
    changed = copy.deepcopy(config)
    changed["fm"]["lr"] *= 2
    with pytest.raises(ValueError, match="config hash"):
        train_flow(run, changed, 101, CPU, resume=True)
    fm = train_flow(run, config, 101, CPU, resume=True)
    assert fm["images_seen"] == 48 and fm["parameters"] > 0 and fm["flops_estimate"] > 0
    actual, expected = [torch.load(path / "fm_101/last.pt", weights_only=True) for path in (run, control)]
    for key in ("model", "ema", "optimizer", "scheduler", "rng", "global_step"):
        assert_identical(actual[key], expected[key])
    for key in ("order", "epoch", "index"):
        assert_identical(actual["data"][key], expected["data"][key])
    assert actual["data"]["epoch"] == 1
    with pytest.raises(ValueError, match="synthetic"):
        evaluate(run, config, 101, CPU, budget="confirm_50k")
    config["evaluation"]["max_reference_l2"] = 0.0
    with pytest.warns(RuntimeWarning, match="provisional reference"):
        report = evaluate(run, config, 101, CPU)
    artifact = json.loads((run / "fm_101/eval_smoke_321.json").read_text(encoding="utf-8"))
    assert artifact["pair_hash"] == report["pair_hash"]
    assert artifact["sample_count"] == 16 and artifact["protocol"]["real_split"] == "val"
    assert artifact["reference_convergence"]["converged"] is False
    assert artifact["reference"]["nfe"] == 256 and artifact["reference"]["steps"] == 128
    assert artifact["reference"]["fid"] is None and artifact["reference"]["kid"] is None
    assert "pooled_rgb_mean_distance" in artifact["real_vs_real"]
    rows = artifact["results"]
    assert [(row["solver"], row["nfe"]) for row in rows] == [
        (solver, nfe) for solver in ("euler", "heun") for nfe in NFES
    ]
    for row in rows:
        assert row["nfe"] == row["cost"]["conditional_evals"] == row["cost"]["sample_forward_equivalents"]
        assert row["cost"]["unconditional_evals"] == 0
        assert row["steps"] * (1 if row["solver"] == "euler" else 2) == row["nfe"]
        assert row["primary"] == (row["nfe"] in (4, 8))
        assert len(row["class_coverage"]) == 10
        assert row["delta_fid"] is None and row["delta_kid"] is None
        paired = row["paired"]
        gains = torch.tensor(paired["rgb_l2"]) / (torch.tensor(paired["latent_l2"]) + 1e-12)
        torch.testing.assert_close(torch.tensor(paired["directional_gain"]), gains)
    diagnostics = artifact["diagnostics"]
    assert len(diagnostics["decoder_jacobian_norm"]) == diagnostics["count"] == 4
    assert [row["time"] for row in diagnostics["nodes"]] == [1.0, 0.5, 0.0]
    costs = diagnostics["cost"]
    assert costs["jvp_calls"] == 11 and costs["vjp_calls"] == 4
    assert costs["diagnostic_model_calls"] == costs["model_calls"] == 15 and costs["decoder_calls"] == 3


def test_uneven_batches_keep_sampler_pairing_and_nfe(tmp_path):
    config = read_config(CONFIGS / "l1_smoke.yaml")
    split = get_split(config["data"], "val")
    protocol = FeatureProtocol(config["data"], "val", split, tmp_path, CPU, 6)
    options = {**config["evaluation"], "batch_size": 6, "diagnostic_samples": 9}
    noise = torch.ones(16, 4, 8, 8)
    labels = torch.arange(16) % 10

    def field(state, time, classes):
        return classes[:, None, None, None].expand_as(state).float()

    def decode(state):
        return torch.nn.functional.interpolate(state[:, :3], scale_factor=4)

    for solver in ("euler", "heun"):
        row, terminal, decoded, path = sample_budget(
            field, decode, protocol, noise, labels, options, solver, 4, trajectory=True
        )
        assert torch.equal(terminal, noise - labels[:, None, None, None])
        assert len(decoded) == 9 and torch.equal(path[0][1], noise[:9]) and torch.equal(path[-1][1], terminal[:9])
        assert row["cost"]["batches"] == 3 and row["cost"]["conditional_evals"] == 12
        assert row["cost"]["forward_equivalents_per_sample"] == 4
        assert row["cost"]["forward_equivalents_all_samples"] == 64
