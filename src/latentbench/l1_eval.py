import hashlib
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .accounting import EvaluationContext, hardware_info
from .data import Split, file_hash, get_split, normalize, quantize, write_json
from .diagnostics import estimate_spectral_norm, kinematics
from .flow_trainer import load_ema
from .interpolants import sampling_grid
from .latent_cache import load_ae
from .metrics import real_vs_real
from .progress import progress, stage
from .reproducibility import config_hash
from .solvers import euler, heun

BUDGETS = {"smoke": 16, "screen_10k": 10000, "confirm_50k": 50000}
NFES = (4, 8, 16, 32, 64, 128)


class FeatureProtocol:
    def __init__(self, data: dict, split: str, dataset: Split, directory: Path, device: torch.device, batch: int):
        self.synthetic = data["name"] == "synthetic"
        self.device = device
        self.batch = batch
        self.labels = dataset.labels
        if self.synthetic:
            backend = "synthetic_pooled_rgb_no_inception"
        else:
            from cleanfid import fid

            if version("clean-fid") != "0.1.35":
                raise RuntimeError("use clean-fid==0.1.35 for this protocol")
            stage(f"Loading Inception ({split})")
            self.resize = fid.build_resizer("clean")
            self.model = fid.build_feature_extractor("clean", device=device, use_dataparallel=False)
            backend = "clean-fid==0.1.35/clean/inception_v3"
        self.metadata = {
            "backend": backend, "dataset": data["name"], "real_split": split, "split_hash": dataset.digest,
            "input": "RGB uint8 [0,255]", "real_count": len(dataset.images),
        }
        if not self.synthetic:
            self.metadata.update(pillow=version("pillow"), scipy=version("scipy"), resize="clean/PIL-bicubic-299")
        cache = directory / ("real_" + config_hash(self.metadata) + ".pt")
        if not cache.exists():
            features = self.extract(dataset.images)
            payload = {"metadata": self.metadata, "features": features}
            if not self.synthetic:
                payload["mean"] = features.mean(0)
                payload["covariance"] = torch.from_numpy(np.cov(features.numpy(), rowvar=False))
            torch.save(payload, cache)
        saved = torch.load(cache, map_location="cpu", weights_only=True)
        if saved["metadata"] != self.metadata or len(saved["features"]) != len(self.labels):
            raise ValueError("real feature cache mismatch")
        self.real = saved["features"]
        if not self.synthetic:
            self.real_stats = (saved["mean"].numpy(), saved["covariance"].numpy())
        self.metadata = {**self.metadata, "real_statistics_cache": cache.name, "kid_subsets": 100,
                         "kid_max_subset_size": 1000, "kid_seed": 71}

    @torch.no_grad()
    def extract(self, images: Tensor) -> Tensor:
        if images.dtype != torch.uint8 or images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("metrics require [B,3,H,W] uint8")
        if self.synthetic:
            return torch.nn.functional.avg_pool2d(images.float() / 255, 8).flatten(1)
        from cleanfid import fid

        features = []
        batches = images.split(self.batch)
        if len(batches) > 1:
            batches = progress(batches, "Inception features")
        for batch in batches:
            resized = np.stack([self.resize(image) for image in batch.permute(0, 2, 3, 1).numpy()])
            values = fid.get_batch_features(torch.from_numpy(resized).permute(0, 3, 1, 2), self.model, self.device)
            features.append(torch.from_numpy(values))
        return torch.cat(features)

    def compare(self, generated: Tensor, real: Tensor | None = None, *, kid: bool = True) -> dict:
        if self.synthetic:
            return {"fid": None, "kid": None}
        from cleanfid import fid

        first = (self.real if real is None else real).numpy()
        second = generated.numpy()
        stats = self.real_stats if real is None else (first.mean(0), np.cov(first, rowvar=False))
        stage("Computing FID" if kid else "Computing rFID")
        distance = fid.frechet_distance(*stats, second.mean(0), np.cov(second, rowvar=False))
        result = {"fid": float(distance), "kid": None}
        if kid:
            stage("Computing KID")
            previous = np.random.get_state()
            try:
                np.random.seed(self.metadata["kid_seed"])
                result["kid"] = float(fid.kernel_distance(first, second, self.metadata["kid_subsets"],
                                                          self.metadata["kid_max_subset_size"]))
            finally:
                np.random.set_state(previous)
        return result

    def null(self, repeats: int, seed: int) -> dict:
        half = len(self.real) // 2
        if self.synthetic:
            return {"pooled_rgb_mean_distance": real_vs_real(self.real, [half], repeats=repeats, seed=seed)}
        kernel_values = []

        def distances(first: Tensor, second: Tensor) -> Tensor:
            stage(f"Real vs real {len(kernel_values) + 1}/{repeats}")
            values = self.compare(first, second)
            kernel_values.append(values["kid"])
            return torch.tensor(values["fid"], dtype=torch.float64)

        scores = real_vs_real(self.real, [half], repeats=repeats, seed=seed, metric=distances)
        return {"size_per_group": half, "repeats": repeats, "seed": seed, "fid": scores[half],
                "kid": distribution(torch.tensor(kernel_values, dtype=torch.float64))}

    def coverage(self, features: Tensor, labels: Tensor) -> dict:
        rows = {}
        for category in progress(range(10), "Coverage", unit="class"):
            real = self.real[self.labels == category]
            generated = features[labels == category]
            fraction = None
            if len(real) > 1 and len(generated):
                distances = torch.cdist(real, real)
                distances.fill_diagonal_(float("inf"))
                radii = distances.amin(1)
                nearest = torch.cdist(real, generated).amin(1)
                fraction = (nearest <= radii).float().mean().item()
            rows[str(category)] = {"real": len(real), "generated": len(generated), "coverage": fraction}
        return rows


@torch.no_grad()
def reconstruction_metrics(model, dataset: Split, data: dict, split: str, directory: Path,
                           batch_size: int, device: torch.device) -> dict:
    protocol = FeatureProtocol(data, split, dataset, directory, device, batch_size)
    context = EvaluationContext(lambda state, time: state, decoder=model.decoder)
    features = []
    error = 0.0
    for batch in progress(dataset.images.split(batch_size), f"rFID {split}"):
        images = normalize(batch, device)
        means, _ = model.encode(images)
        decoded = context.decode(means)
        error += (decoded - images).abs().sum().item()
        features.append(protocol.extract(quantize(decoded)))
    distance = protocol.compare(torch.cat(features), kid=False)["fid"]
    return {"rfid": distance, "l1": error / dataset.images.numel(), "protocol": protocol.metadata,
            "decoder_calls": context.ledger.decoder_calls}


def distribution(values: Tensor) -> dict:
    values = values.detach().cpu().double().flatten()
    low, median, high = values.quantile(values.new_tensor([0.05, 0.5, 0.95])).tolist()
    return {"mean": values.mean().item(), "q05": low, "q50": median, "q95": high}


def sample_norm(values: Tensor) -> Tensor:
    return torch.linalg.vector_norm(values.flatten(1), dim=1)


def combine_costs(ledgers: list[dict]) -> dict:
    total = {"batches": len(ledgers), "hardware": ledgers[0]["hardware"]}
    for key in ("model_calls", "conditional_evals", "unconditional_evals", "sample_forward_equivalents",
                "diagnostic_model_calls", "jvp_calls", "vjp_calls", "decoder_calls", "decoder_jacobian_calls",
                "accepted_steps", "rejected_steps", "skipped_correctors", "wall_clock_sec"):
        total[key] = sum(row[key] for row in ledgers)
    for key in ("peak_memory_mb", "peak_cuda_memory_mb"):
        total[key] = max((row[key] for row in ledgers if row[key] is not None), default=None)
    total["skip_final_corrector"] = any(row["skip_final_corrector"] for row in ledgers)
    return total


def conditional_context(model, decoder, labels: Tensor) -> EvaluationContext:
    return EvaluationContext(lambda state, time: model(state, time, labels), is_conditional=True, decoder=decoder)


@torch.no_grad()
def sample_budget(model, decoder, protocol: FeatureProtocol, noise: Tensor, labels: Tensor,
                  options: dict, solver: str, nfe: int, *, trajectory: bool = False) -> tuple:
    if solver not in ("euler", "heun") or nfe <= 0 or (solver == "heun" and nfe % 2):
        raise ValueError("invalid solver or NFE budget")
    method = heun if solver == "heun" else euler
    steps = nfe // 2 if method is heun else nfe
    grid = sampling_grid(steps, device=protocol.device, dtype=torch.float32)
    intervals = options["trajectory_intervals"] if trajectory else 1
    if intervals < 1 or steps % intervals:
        raise ValueError("trajectory intervals must divide the reference step count")
    stride = steps // intervals
    count = min(options["diagnostic_samples"], len(noise))
    path = [[] for _ in range(intervals + 1)]
    latents, decoded_subset, features, costs = [], [], [], []
    starts = range(0, len(noise), options["batch_size"])
    for start in progress(starts, f"{solver} NFE={nfe} ({len(noise)} samples)"):
        end = start + options["batch_size"]
        state = noise[start:end].to(protocol.device)
        context = conditional_context(model, decoder, labels[start:end].to(protocol.device))
        take = max(0, min(count - start, len(state)))
        if trajectory and take:
            path[0].append(state[:take].cpu())
        for node in range(intervals):
            state = method(context, state, grid[node * stride:(node + 1) * stride + 1])
            if trajectory and take:
                path[node + 1].append(state[:take].cpu())
        decoded = context.decode(state)
        latents.append(state.cpu())
        if take:
            decoded_subset.append(decoded[:take].cpu())
        ledger = context.ledger
        if ledger.sample_forward_equivalents != nfe or ledger.conditional_evals != nfe or ledger.unconditional_evals:
            raise RuntimeError("unmatched conditional sampling budget")
        costs.append(ledger.export())
        features.append(protocol.extract(quantize(decoded)))
    vectors = torch.cat(features)
    scores = protocol.compare(vectors)
    total = combine_costs(costs)
    total["forward_equivalents_per_sample"] = nfe
    total["forward_equivalents_all_samples"] = nfe * len(noise)
    result = {"solver": solver, "nfe": nfe, "steps": steps, "primary": nfe in (4, 8), **scores,
              "cost": total, "class_coverage": protocol.coverage(vectors, labels)}
    traced = [(float(time), torch.cat(parts)) for time, parts in zip(grid[::stride], path)] if trajectory else []
    return result, torch.cat(latents), torch.cat(decoded_subset), traced


@torch.no_grad()
def trajectory_diagnostics(model, decoder, labels: Tensor, traced: list, options: dict, device: torch.device) -> dict:
    iterations = options["power_iterations"]
    count = len(traced[-1][1])
    costs, decoder_norms = [], []
    nodes = [{"time": time, "acceleration_norm": [], "curvature": [], "velocity_jacobian_norm": []}
             for time, _ in traced]
    for start in progress(range(0, count, options["batch_size"]), "Trajectory diagnostics"):
        end = min(count, start + options["batch_size"])
        context = conditional_context(model, decoder, labels[start:end].to(device))
        terminal = traced[-1][1][start:end].to(device)
        decoder_norms.append(estimate_spectral_norm(context, terminal, time=None, iterations=iterations).cpu())
        for row, (instant, states) in zip(nodes, traced):
            state = states[start:end].to(device)
            time = state.new_tensor(instant)
            motion = kinematics(context, state, time)
            norms = estimate_spectral_norm(context, state, time=time, iterations=iterations)
            row["acceleration_norm"].extend(sample_norm(motion.acceleration).tolist())
            row["curvature"].extend(motion.curvature.tolist())
            row["velocity_jacobian_norm"].extend(norms.tolist())
        costs.append(context.ledger.export())
    return {"count": count, "indices": list(range(count)), "decoder_jacobian_norm": torch.cat(decoder_norms).tolist(),
            "nodes": nodes, "cost": combine_costs(costs)}


def difference(value: float | None, baseline: float | None) -> float | None:
    return None if value is None or baseline is None else value - baseline


def paired_errors(candidate: tuple, reference: tuple) -> dict:
    result, terminal, rgb, _ = candidate
    baseline, latents, decoded, _ = reference
    latent_error = sample_norm(terminal[:len(decoded)] - latents[:len(decoded)])
    rgb_error = sample_norm(rgb - decoded)
    return {
        **result, "delta_fid": difference(result["fid"], baseline["fid"]),
        "delta_kid": difference(result["kid"], baseline["kid"]),
        "paired": {"latent_l2": latent_error.tolist(), "rgb_l2": rgb_error.tolist(),
                   "directional_gain": (rgb_error / (latent_error + 1e-12)).tolist()},
    }

def tensor_hash(values: Tensor) -> str:
    return hashlib.sha256(values.contiguous().numpy().tobytes()).hexdigest()


def evaluate(directory: Path, config: dict, seed: int, device: torch.device, *,
             budget: str | None = None, sample_seed: int | None = None) -> dict:
    options = dict(config["evaluation"])
    if budget is not None:
        options["budget"] = budget
    if sample_seed is not None:
        options["sample_seed"] = sample_seed
    mode = options["budget"]
    size = BUDGETS[mode]
    if options["diagnostic_samples"] < 1:
        raise ValueError("paired diagnostics require at least one sample")
    ae, summary = load_ae(directory, device)
    synthetic = summary["data"]["name"] == "synthetic"
    if synthetic and mode != "smoke":
        raise ValueError("synthetic data is restricted to smoke")
    model = load_ema(directory, summary, config["fm"], seed, device)
    output = directory / f"fm_{seed}"
    split = "test" if mode == "confirm_50k" else "val"
    real = get_split(summary["data"], split)
    if real.digest != summary["split_hashes"][split]:
        raise ValueError("evaluation split hash changed")
    protocol = FeatureProtocol(summary["data"], split, real, directory, device, options["batch_size"])
    generator = torch.Generator().manual_seed(options["sample_seed"])
    noise = torch.randn(size, summary["C"], 8, 8, generator=generator, dtype=torch.float32)
    labels = torch.arange(size) % 10

    def decoder(state: Tensor) -> Tensor:
        return ae.decoder(state / summary["latent_scale"])

    # Heun 128 is reused in the comparison table. Heun 256 is an extra reference.
    runs = 2 * len(NFES) + 1
    run = 0

    def sample(solver: str, nfe: int, *, trajectory: bool = False) -> tuple:
        nonlocal run
        run += 1
        stage(f"{mode} seed={seed} | sampling {run}/{runs} | {solver} NFE={nfe}")
        return sample_budget(model, decoder, protocol, noise, labels, options, solver, nfe, trajectory=trajectory)

    lower = sample("heun", 128)
    reference = sample("heun", 256, trajectory=True)
    gap = distribution(sample_norm(lower[1] - reference[1]))
    fid_delta = difference(lower[0]["fid"], reference[0]["fid"])
    fid_gap = None if fid_delta is None else abs(fid_delta)
    latent_ok = gap["mean"] <= options["max_reference_l2"]
    fid_ok = None if fid_gap is None else fid_gap <= options["max_reference_fid_gap"]
    converged = False if not latent_ok else fid_ok
    message = None
    if converged is False:
        message = "Heun 128 vs 256 exceeds tolerance; deltas use a provisional reference only"
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    elif converged is None:
        message = "Synthetic smoke: FID convergence was not evaluated"
    convergence = {"solver": "heun", "lower_nfe": 128, "reference_nfe": 256, "latent_l2": gap,
                   "fid_abs_gap": fid_gap, "latent_ok": latent_ok, "fid_ok": fid_ok, "converged": converged,
                   "warning": message, "heun_128_fid": lower[0]["fid"], "heun_256_fid": reference[0]["fid"]}
    diagnostics = trajectory_diagnostics(model, decoder, labels, reference[3], options, device)
    stage(f"Reference convergence: {converged}")
    rows = []
    for solver in ("euler", "heun"):
        for nfe in NFES:
            candidate = lower if (solver, nfe) == ("heun", 128) else sample(solver, nfe)
            rows.append(paired_errors(candidate, reference))
    record = {
        "ae": directory.name, "ae_hash": summary["ae_hash"], "seed": seed,
        "fm_checkpoint_sha256": file_hash(output / "last.pt"), "weights": "final_ema",
        "fm_config": config["fm"], "device_torch": str(torch.__version__),
        "latent_scale": summary["latent_scale"], "sample_count": size, "hardware": hardware_info(device),
        "options": options, "dtype": "float32", "label_order": "arange(n) % 10",
        "pair_hash": config_hash({"noise_sha256": tensor_hash(noise), "labels_sha256": tensor_hash(labels)}),
        "protocol": protocol.metadata, "reference_convergence": convergence, "reference": reference[0],
        "diagnostics": diagnostics, "results": rows,
        "real_vs_real": protocol.null(options["null_repeats"], options["sample_seed"]),
    }
    write_json(output / f"eval_{mode}_{options['sample_seed']}.json", record)
    return record
