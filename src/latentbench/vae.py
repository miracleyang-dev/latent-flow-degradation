import math
from pathlib import Path

import torch
from torch import Tensor, nn

from .data import file_hash, get_split, next_batch, normalize, seed_all, training_cursor, write_json
from .progress import progress
from .reproducibility import config_hash


class ConvVAE(nn.Module):
    def __init__(self, channels: int, width: int, factor: int):
        super().__init__()
        if factor != 4:
            raise ValueError("L1 fixes f=4 for 32x32 images")
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(width, 2 * width, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(2 * width, 2 * width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(2 * width, 2 * channels, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(channels, 2 * width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(2 * width, 2 * width, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2), nn.Conv2d(2 * width, width, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2), nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, 3, 3, padding=1), nn.Tanh(),
        )

    def encode(self, images: Tensor) -> tuple[Tensor, Tensor]:
        mean, logvar = self.encoder(images).chunk(2, dim=1)
        return mean, logvar.clamp(-20, 10)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mean, logvar = self.encode(images)
        latent = mean + (0.5 * logvar).exp() * torch.randn_like(mean)
        return self.decoder(latent), mean, logvar


def build_vae(config: dict) -> ConvVAE:
    return ConvVAE(config["channels"], config["width"], config["f"])


def kl_elements(mean: Tensor, logvar: Tensor) -> Tensor:
    return 0.5 * (mean.square() + logvar.exp() - 1 - logvar)


def latent_statistics(means: Tensor, logvars: Tensor, use_scale: bool) -> dict:
    flat = means.flatten(1).double()
    deviation = flat.std(correction=0).item()
    if not math.isfinite(deviation) or deviation <= 0:
        raise ValueError("invalid train latent standard deviation")
    divergence = kl_elements(means, logvars).flatten(1)
    variance = logvars.exp().flatten()
    quantiles = variance.quantile(variance.new_tensor([0.05, 0.5, 0.95]))
    spectrum = torch.linalg.eigvalsh(torch.cov(flat.T)).clamp_min(0).flip(0)
    if not spectrum.sum() > 0:
        raise ValueError("collapsed latent covariance")
    probabilities = spectrum / spectrum.sum()
    effective_rank = (-torch.special.xlogy(probabilities, probabilities).sum()).exp()
    power = torch.fft.fft2(means, norm="ortho").abs().square().mean((0, 1))
    frequencies = torch.fft.fftfreq(means.shape[-1])
    radius = torch.hypot(frequencies[:, None], frequencies[None, :])
    high_fraction = (power[radius >= 0.25].sum() / power.sum()).item()
    return {
        "kl_per_dim": divergence.mean().item(), "kl_total": divergence.sum(1).mean().item(),
        "posterior_variance": dict(mean=variance.mean().item(), q05=quantiles[0].item(),
                                   q50=quantiles[1].item(), q95=quantiles[2].item()),
        "covariance_eigenvalues": spectrum.tolist(), "effective_rank": effective_rank.item(),
        "radial_energy": {"cutoff_cycles_per_pixel": 0.25, "high": high_fraction, "low": 1 - high_fraction},
        "train_std": deviation, "latent_scale": 1.0 / deviation if use_scale else 1.0,
    }


@torch.no_grad()
def encode_images(model: ConvVAE, images: Tensor, batch_size: int, device: torch.device) -> tuple[Tensor, Tensor]:
    means, logvars = [], []
    for batch in progress(images.split(batch_size), "Encode latents"):
        mean, logvar = model.encode(normalize(batch, device))
        means.append(mean.cpu())
        logvars.append(logvar.cpu())
    return torch.cat(means), torch.cat(logvars)


def train_vae(config: dict, output: Path, device: torch.device) -> dict:
    from .l1_eval import reconstruction_metrics

    options = config["ae"]
    data = config["data"]
    if (output / "ae.pt").exists():
        raise FileExistsError("AE is already frozen; use a fresh output directory")
    if options["steps"] < 1 or options["beta_kl"] < 0:
        raise ValueError("invalid VAE step count or KL weight")
    seed_all(options["seed"])
    train = get_split(data, "train")
    batch_size = options["batch_size"]
    model = build_vae(options).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["lr"])
    cursor = training_cursor(len(train.labels))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "ae_train.csv").open("w", encoding="utf-8") as stream:
        stream.write("step,l1,kl_per_dim,kl_total,loss\n")
        steps = progress(range(1, options["steps"] + 1), "VAE", unit="step")
        for step in steps:
            indices = next_batch(cursor, len(train.labels), batch_size)
            images = normalize(train.images[indices], device)
            prediction, mean, logvar = model(images)
            reconstruction = (images - prediction).abs().mean()
            terms = kl_elements(mean, logvar).flatten(1)
            loss = reconstruction + options["beta_kl"] * terms.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step == 1 or step % 100 == 0 or step == options["steps"]:
                value = loss.item()
                steps.set_postfix_str(f"loss={value:.5f}", refresh=False)
                stream.write(f"{step},{reconstruction.item()},{terms.mean().item()},{terms.sum(1).mean().item()},{value}\n")
                stream.flush()
    model.eval()
    means, logvars = encode_images(model, train.images, batch_size, device)
    stats = latent_statistics(means, logvars, options.get("use_latent_scale", True))
    factor, channels = options["f"], options["channels"]
    tokens = (32 // factor) ** 2
    checkpoint = output / "ae.pt"
    metadata = {
        "ae": options, "data": data, "train_hash": train.digest, "latent_scale": stats["latent_scale"],
        "encoding": "posterior_mean", "selection": "fixed_final_step",
    }
    torch.save({"model": model.state_dict(), "metadata": metadata}, checkpoint)
    summary = {
        **metadata, **stats, "ae_hash": file_hash(checkpoint), "config_hash": config_hash(config),
        "f": factor, "C": channels, "N_token": tokens, "d_z": channels * tokens, "C_over_f2": channels / factor**2,
        "reduction": {"L1": "mean(B,C,H,W)", "KL": "mean(B,d_z)", "kl_total": "mean_B(sum_d_z)"},
        "split_hashes": {"train": train.digest}, "statistics_split": "train", "rfid": {},
    }
    for split in ("val", "test"):
        dataset = get_split(data, split)
        summary["split_hashes"][split] = dataset.digest
        summary["rfid"][split] = reconstruction_metrics(model, dataset, data, split, output, batch_size, device)
    write_json(output / "ae_summary.json", summary)
    return summary
