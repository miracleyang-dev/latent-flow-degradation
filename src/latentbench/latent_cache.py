import json
from pathlib import Path

import torch

from .data import file_hash, get_split, write_json
from .reproducibility import cache_key
from .vae import build_vae, encode_images


def load_ae(directory: Path, device: torch.device) -> tuple:
    summary = json.loads((directory / "ae_summary.json").read_text(encoding="utf-8"))
    checkpoint = directory / "ae.pt"
    if file_hash(checkpoint) != summary["ae_hash"]:
        raise ValueError("AE checkpoint hash mismatch")
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if any(summary[key] != value for key, value in saved["metadata"].items()):
        raise ValueError("AE metadata or latent_scale mismatch")
    model = build_vae(summary["ae"])
    model.load_state_dict(saved["model"])
    return model.to(device).eval().requires_grad_(False), summary


def cache_spec(summary: dict) -> dict:
    transform = {"input": "rgb_uint8_to_minus1_plus1", "encoding": summary["encoding"],
                 "indices_hash": summary["train_hash"], "augmentation": "none"}
    key = cache_key(ae_hash=summary["ae_hash"], split="train", transform=transform,
                    scaling=summary["latent_scale"], dtype=torch.float32)
    return {"key": key, "ae_hash": summary["ae_hash"], "split": "train", "transform": transform,
            "latent_scale": summary["latent_scale"], "dtype": "torch.float32"}


def extract_latents(directory: Path, device: torch.device) -> dict:
    model, summary = load_ae(directory, device)
    train = get_split(summary["data"], "train")
    if train.digest != summary["train_hash"]:
        raise ValueError("training split changed")
    means, _ = encode_images(model, train.images, summary["ae"]["batch_size"], device)
    latents = means * summary["latent_scale"]
    if summary["ae"].get("use_latent_scale", True) and abs(latents.std(correction=0).item() - 1) > 1e-4:
        raise ValueError("locked scale no longer normalizes training latents")
    spec = cache_spec(summary)
    target = directory / (spec["key"] + ".pt")
    torch.save({"spec": spec, "latents": latents, "labels": train.labels}, target)
    manifest = {**spec, "count": len(latents), "shape": list(latents.shape), "sha256": file_hash(target)}
    write_json(directory / "latent_cache.json", manifest)
    return manifest


def load_cache(directory: Path, summary: dict) -> dict:
    spec = cache_spec(summary)
    manifest = json.loads((directory / "latent_cache.json").read_text(encoding="utf-8"))
    if any(manifest.get(key) != value for key, value in spec.items()):
        raise ValueError("latent cache key or scale mismatch")
    target = directory / (spec["key"] + ".pt")
    if file_hash(target) != manifest["sha256"]:
        raise ValueError("corrupt latent cache")
    saved = torch.load(target, weights_only=True, map_location="cpu")
    if saved["spec"] != spec or saved["latents"].dtype != torch.float32:
        raise ValueError("latent cache metadata mismatch")
    return saved
