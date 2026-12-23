import copy
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.utils.flop_counter import FlopCounterMode

from .accounting import EvaluationContext, hardware_info, peak_memory_mb
from .data import next_batch, seed_all, training_cursor, write_json
from .interpolants import LINEAR, batch_time
from .latent_cache import cache_spec, load_ae, load_cache
from .progress import progress
from .reproducibility import config_hash, load_checkpoint, save_checkpoint
from .unet import ConditionalUNet


def fm_contract(summary: dict, options: dict, seed: int) -> dict:
    if seed not in options["seeds"]:
        raise ValueError("unregistered FM seed")
    if options["p_t"] not in ("uniform", "logit_normal") or options["w_t"] != 1:
        raise ValueError("expected uniform or logit_normal time and w_t=1")
    if options["save_every"] <= 0 or not 0 <= options["ema_decay"] < 1:
        raise ValueError("invalid checkpoint interval or EMA decay")
    return {"options": options, "seed": seed, "cache": cache_spec(summary),
            "coupling": "independent", "interpolant": "linear", "loss": "mean(B,C,H,W)"}


def flow_pair(data: Tensor, noise: Tensor, times: Tensor) -> tuple[Tensor, Tensor]:
    coeff = LINEAR(batch_time(data, times))
    return coeff.alpha * data + coeff.sigma * noise, coeff.dalpha * data + coeff.dsigma * noise


def train_flow(
    directory: Path, config: dict, seed: int, device: torch.device, *,
    resume: bool = False, stop_after: int | None = None,
) -> dict:
    options = config["fm"]
    _, summary = load_ae(directory, torch.device("cpu"))
    cached = load_cache(directory, summary)
    contract = fm_contract(summary, options, seed)
    output = directory / f"fm_{seed}"
    output.mkdir(exist_ok=True)
    checkpoint = output / "last.pt"
    if checkpoint.exists() and not resume:
        raise FileExistsError("existing FM checkpoint; use --resume or a new directory")
    seed_all(seed)
    use_cuda = device.type == "cuda"
    mixed = options["bf16"] and use_cuda
    if mixed and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bf16 training requested on unsupported CUDA device")
    model = ConditionalUNet(summary["C"], options["width"]).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=options["steps"])
    components = dict(config=contract, model=model, ema=ema, optimizer=optimizer, scheduler=scheduler)
    size = len(cached["labels"])
    batch_size = options["batch_size"]
    start = 0
    if resume:
        start, cursor = load_checkpoint(checkpoint, **components)
        if use_cuda:
            if "cuda_rng" not in cursor:
                raise ValueError("cannot resume CUDA without device RNG state")
            torch.cuda.set_rng_state(cursor["cuda_rng"], device)
        elif "cuda_rng" in cursor:
            raise ValueError("resume requires the original device type")
    else:
        cursor = training_cursor(size)
        cursor.update(wall_clock_sec=0.0, peak_cuda_memory_mb=None, peak_memory_mb=0.0)
    stop = options["steps"] if stop_after is None else stop_after
    if not start < stop <= options["steps"]:
        raise ValueError("stop step must advance within the original training horizon")
    if use_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    previous_seconds = cursor["wall_clock_sec"]
    steps = progress(range(start + 1, stop + 1), f"FM seed={seed}", unit="step", initial=start, total=stop)
    for step in steps:
        indices = next_batch(cursor, size, batch_size)
        data = cached["latents"][indices].to(device)
        labels = cached["labels"][indices].to(device)
        noise = torch.randn_like(data)
        if options["p_t"] == "uniform":
            times = torch.rand(batch_size, device=device)
        else:
            times = torch.randn(batch_size, device=device).sigmoid()
        state, target = flow_pair(data, noise, times)
        context = EvaluationContext(lambda position, instant: model(position, instant, labels), is_conditional=True)
        optimizer.zero_grad(set_to_none=True)
        counter = FlopCounterMode(display=False) if step == 1 else None
        with counter if counter is not None else nullcontext():
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed):
                loss = (context.velocity(state, times) - target).square().mean()
            loss.backward()
        if counter is not None:
            cursor["step_flops"] = counter.get_total_flops()
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            for average, parameter in zip(ema.parameters(), model.parameters()):
                average.lerp_(parameter, 1 - options["ema_decay"])
        if step == start + 1 or step % 100 == 0 or step == stop:
            steps.set_postfix_str(f"loss={loss.item():.5f}", refresh=False)
        if step % options["save_every"] and step != stop:
            continue
        if use_cuda:
            torch.cuda.synchronize(device)
            cursor["cuda_rng"] = torch.cuda.get_rng_state(device)
            cursor["peak_cuda_memory_mb"] = max(cursor["peak_cuda_memory_mb"] or 0,
                                                 torch.cuda.max_memory_allocated(device) / 2**20)
        cursor["wall_clock_sec"] = previous_seconds + perf_counter() - started
        cursor["peak_memory_mb"] = max(cursor["peak_memory_mb"], peak_memory_mb())
        save_checkpoint(checkpoint, global_step=step, data_state=cursor, **components)
        result = {
            "config": contract, "config_hash": config_hash(contract), "global_step": step,
            "images_seen": step * batch_size, "parameters": sum(param.numel() for param in model.parameters()),
            "flops_estimate": step * cursor["step_flops"], "flops_per_step": cursor["step_flops"],
            "flops_method": "torch FlopCounterMode: first forward+backward supported ops, fixed batch",
            "hardware": hardware_info(device), "bf16_active": mixed, "loss": loss.item(),
            "wall_clock_sec": cursor["wall_clock_sec"], "peak_memory_mb": cursor["peak_memory_mb"],
            "peak_cuda_memory_mb": cursor["peak_cuda_memory_mb"], "checkpoint": checkpoint.name,
        }
        write_json(output / "fm_summary.json", result)
    return result


def load_ema(directory: Path, summary: dict, options: dict, seed: int, device: torch.device) -> ConditionalUNet:
    contract = fm_contract(summary, options, seed)
    saved = torch.load(directory / f"fm_{seed}" / "last.pt", weights_only=True, map_location="cpu")
    if saved["config_hash"] != config_hash(contract) or saved["global_step"] != options["steps"]:
        raise ValueError("evaluation requires the matching, fixed final FM checkpoint")
    model = ConditionalUNet(summary["C"], options["width"])
    model.load_state_dict(saved["ema"])
    return model.to(device).eval().requires_grad_(False)
