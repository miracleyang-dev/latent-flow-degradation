import os
import platform
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from time import perf_counter
from typing import Protocol

import torch
from torch import Tensor

Field = Callable[[Tensor, Tensor], Tensor]
GuidedField = Callable[[Tensor, Tensor, Tensor], Tensor]


class Decoder(Protocol):
    def __call__(self, state: Tensor) -> Tensor: ...
    def jacobian(self, state: Tensor) -> Tensor: ...


def hardware_info(device: torch.device | str = "cpu") -> dict:
    device = torch.device(device)
    info = {
        "device": device.type,
        "processor": platform.processor() or platform.machine(),
        "architecture": platform.machine(),
        "logical_cores": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
    }
    if device.type == "cuda":
        info.update(
            device_index=device.index if device.index is not None else torch.cuda.current_device(),
            gpu_name=torch.cuda.get_device_name(device),
            cuda_version=torch.version.cuda,
        )
    return info


def peak_memory_mb() -> float:
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / 2**20
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 2**10)


@dataclass(slots=True)
class CostLedger:
    model_calls: int = 0
    conditional_evals: int = 0
    unconditional_evals: int = 0
    sample_forward_equivalents: int = 0
    accepted_steps: int = 0
    rejected_steps: int = 0
    diagnostic_model_calls: int = 0
    jvp_calls: int = 0
    vjp_calls: int = 0
    decoder_calls: int = 0
    decoder_jacobian_calls: int = 0
    skip_final_corrector: bool = False
    skipped_correctors: int = 0
    wall_clock_sec: float = 0.0
    peak_memory_mb: float = 0.0
    peak_cuda_memory_mb: float | None = None
    hardware: dict = field(default_factory=hardware_info)

    def export(self) -> dict:
        return asdict(self)


class EvaluationContext:
    """Count physical forwards separately from per-sample branch work."""

    __slots__ = ("__field", "__scale", "__packed", "__decoder", "__cost", "__start", "__device", "__conditional")

    def __init__(
        self,
        field: Field | GuidedField,
        *,
        cfg_scale: float | None = None,
        is_conditional: bool = False,
        packed: bool = False,
        decoder: Decoder | None = None,
    ) -> None:
        if not callable(field) or (packed and cfg_scale is None):
            raise ValueError("a callable field is required; packed evaluation requires CFG")
        self.__field = field
        self.__scale = cfg_scale
        self.__conditional = is_conditional
        self.__packed = packed
        self.__decoder = decoder
        self.__cost = CostLedger()
        self.__device: torch.device | None = None
        self.__start = perf_counter()

    def __bind_device(self, device: torch.device) -> None:
        if self.__device is None:
            self.__cost.hardware = hardware_info(device)
            self.__device = device
        elif device != self.__device:
            raise ValueError("use a separate EvaluationContext for each device")

    @property
    def ledger(self) -> CostLedger:
        cuda_peak = None
        if self.__device is not None and self.__device.type == "cuda":
            cuda_peak = torch.cuda.max_memory_allocated(self.__device) / 2**20
        return replace(
            self.__cost,
            hardware=self.__cost.hardware.copy(),
            wall_clock_sec=perf_counter() - self.__start,
            peak_memory_mb=peak_memory_mb(),
            peak_cuda_memory_mb=cuda_peak,
        )

    def __forward(self, state: Tensor, time: Tensor, mask: Tensor | None, diagnostic: bool) -> Tensor:
        cost = self.__cost
        cost.model_calls += 1
        cost.diagnostic_model_calls += int(diagnostic)
        if mask is None:
            if self.__conditional:
                cost.conditional_evals += 1
            else:
                cost.unconditional_evals += 1
            cost.sample_forward_equivalents += 1
            result = self.__field(state, time)
        else:
            conditioned = int(mask.any())
            unconditioned = int((~mask).any())
            cost.conditional_evals += conditioned
            cost.unconditional_evals += unconditioned
            cost.sample_forward_equivalents += conditioned + unconditioned
            result = self.__field(state, time, mask)
        if result.shape != state.shape or result.dtype != state.dtype or result.device != state.device:
            raise ValueError("field output must match state shape, dtype and device")
        return result

    def velocity(self, state: Tensor, time: Tensor, *, diagnostic: bool = False) -> Tensor:
        self.__bind_device(state.device)
        if self.__scale is None:
            return self.__forward(state, time, None, diagnostic)
        if state.ndim < 2 or not len(state) or time.ndim > 1 or (time.ndim and len(time) != len(state)):
            raise ValueError("CFG requires a nonempty batch and scalar or per-sample times")
        mask = torch.ones(len(state), dtype=torch.bool, device=state.device)
        if self.__packed:
            times = torch.cat((time, time)) if time.ndim else time
            result = self.__forward(torch.cat((state, state)), times, torch.cat((~mask, mask)), diagnostic)
            unconditional, conditional = result.chunk(2)
        else:
            unconditional = self.__forward(state, time, ~mask, diagnostic)
            conditional = self.__forward(state, time, mask, diagnostic)
        return unconditional + self.__scale * (conditional - unconditional)

    def decode(self, state: Tensor) -> Tensor:
        if self.__decoder is None:
            raise ValueError("no decoder configured")
        self.__bind_device(state.device)
        self.__cost.decoder_calls += 1
        return self.__decoder(state)

    def decoder_jacobian(self, state: Tensor) -> Tensor:
        if self.__decoder is None:
            raise ValueError("no decoder configured")
        self.__bind_device(state.device)
        self.__cost.decoder_jacobian_calls += 1
        return self.__decoder.jacobian(state)

    def diagnostic_jvp(
        self, state: Tensor, direction: Tensor, *, time: Tensor | None, time_direction: Tensor | None = None
    ) -> Tensor:
        """Differentiate a velocity forward or, with time=None, a decoder forward."""
        if time is None:
            if time_direction is not None:
                raise ValueError("decoder JVP has no time direction")
            self.__cost.jvp_calls += 1
            return torch.func.jvp(self.decode, (state,), (direction,))[1]

        def evaluate(position: Tensor, instant: Tensor) -> Tensor:
            return self.velocity(position, instant, diagnostic=True)

        if time_direction is None:
            time_direction = torch.zeros_like(time)
        self.__cost.jvp_calls += 1
        return torch.func.jvp(evaluate, (state, time), (direction, time_direction))[1]

    def diagnostic_pullback(self, state: Tensor, *, time: Tensor | None) -> Callable[[Tensor], Tensor]:
        """Share one forward trace and count each actual application of its transpose."""
        def evaluate(position: Tensor) -> Tensor:
            if time is None:
                return self.decode(position)
            return self.velocity(position, time, diagnostic=True)

        _, pullback = torch.func.vjp(evaluate, state)

        def apply(cotangent: Tensor) -> Tensor:
            self.__cost.vjp_calls += 1
            return pullback(cotangent)[0]

        return apply

    def record_step(self, *, accepted: bool) -> None:
        if accepted:
            self.__cost.accepted_steps += 1
        else:
            self.__cost.rejected_steps += 1

    def allow_final_skip(self) -> None:
        self.__cost.skip_final_corrector = True

    def record_skipped_corrector(self) -> None:
        if not self.__cost.skip_final_corrector:
            raise RuntimeError("skipping a corrector requires explicit configuration")
        self.__cost.skipped_correctors += 1


def require_context(context: EvaluationContext) -> None:
    if type(context) is not EvaluationContext:
        raise TypeError("an EvaluationContext is required; raw fields are not accepted")
