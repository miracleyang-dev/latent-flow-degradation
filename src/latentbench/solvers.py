from torch import Tensor

from .accounting import EvaluationContext, require_context
from .interpolants import DATA_TIME, validate_grid


def _integrate(
    context: EvaluationContext, initial: Tensor, grid: Tensor, *, correct: bool, skip_final_corrector: bool
) -> Tensor:
    require_context(context)
    validate_grid(grid)
    if grid.device != initial.device or grid.dtype != initial.dtype:
        raise ValueError("state and time grid must share dtype and device")
    if skip_final_corrector:
        if grid[-1] != DATA_TIME:
            raise ValueError("corrector skip is restricted to the final data endpoint")
        context.allow_final_skip()
    state = initial
    for index, (current, following) in enumerate(zip(grid[:-1], grid[1:])):
        delta = following - current
        first = context.velocity(state, current)
        prediction = state + delta * first
        if correct and skip_final_corrector and index == grid.numel() - 2:
            context.record_skipped_corrector()
            state = prediction
        elif correct:
            second = context.velocity(prediction, following)
            state = state + (delta / 2) * (first + second)
        else:
            state = prediction
        context.record_step(accepted=True)
    return state


def euler(context: EvaluationContext, initial: Tensor, grid: Tensor) -> Tensor:
    return _integrate(context, initial, grid, correct=False, skip_final_corrector=False)


def heun(
    context: EvaluationContext, initial: Tensor, grid: Tensor, *, skip_final_corrector: bool = False
) -> Tensor:
    return _integrate(context, initial, grid, correct=True, skip_final_corrector=skip_final_corrector)
