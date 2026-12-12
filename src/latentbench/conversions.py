from typing import Literal

import torch
from torch import Tensor

from .interpolants import DATA_TIME, EPSILON_T, LINEAR, NOISE_TIME, Interpolant, batch_time

Coordinate = Literal["z0", "epsilon", "velocity", "score"]
COORDINATES = ("z0", "epsilon", "velocity", "score")


def convert(
    state: Tensor,
    time: float | Tensor,
    estimate: Tensor,
    source: Coordinate,
    target: Coordinate,
    *,
    interpolant: Interpolant = LINEAR,
    epsilon_t: float = EPSILON_T,
) -> Tensor:
    """Change coordinates of a posterior mean at fixed (state, time)."""
    if source not in COORDINATES or target not in COORDINATES:
        raise ValueError(f"expected coordinates from {COORDINATES}")
    if state.shape != estimate.shape or state.dtype != estimate.dtype or state.device != estimate.device:
        raise ValueError("state and estimate must share shape, dtype and device")
    times = batch_time(state, time)
    if not 0 < epsilon_t < 0.5 or not torch.all(
        (times >= DATA_TIME + epsilon_t) & (times <= NOISE_TIME - epsilon_t)
    ):
        raise ValueError("singular endpoints: conversion requires epsilon_t <= t <= 1-epsilon_t")
    coeff = interpolant(times)
    alpha, sigma, dalpha, dsigma = coeff
    wronskian = coeff.wronskian
    for value in (alpha, sigma, wronskian):
        if not torch.all(torch.isfinite(value) & (value != 0)):
            raise ValueError("singular interpolant: alpha, sigma and W must be finite and nonzero")
    if source == target:
        return estimate
    if source == "velocity":
        data = (dsigma * state - sigma * estimate) / wronskian
        noise = (alpha * estimate - dalpha * state) / wronskian
    elif source == "z0":
        data = estimate
        noise = (state - alpha * data) / sigma
    else:
        noise = -sigma * estimate if source == "score" else estimate
        data = (state - sigma * noise) / alpha
    if target == "z0":
        return data
    if target == "epsilon":
        return noise
    if target == "score":
        return -noise / sigma
    return dalpha * data + dsigma * noise
