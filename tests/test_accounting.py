import json

import pytest
import torch

from latentbench.accounting import EvaluationContext
from latentbench.analytic_fields import ToyNonlinearDecoder
from latentbench.diagnostics import decompose_error, kinematics, velocity_jacobian
from latentbench.interpolants import sampling_grid
from latentbench.solvers import euler, heun

STATE = torch.tensor([[1.0, 0.2], [0.3, 0.6], [-0.7, 0.2]], dtype=torch.float64)
TIME = STATE.new_tensor(0.5)


@pytest.mark.parametrize("solver, calls", [(euler, 6), (heun, 12)])
def test_physical_forwards(solver, calls, record_property):
    observed = []

    def field(state, time):
        observed.append(float(time))
        return state * time

    context = EvaluationContext(field)
    solver(context, STATE, sampling_grid(6))
    ledger = context.ledger
    assert ledger.model_calls == ledger.sample_forward_equivalents == ledger.unconditional_evals == len(observed) == calls
    assert ledger.accepted_steps == 6 and ledger.rejected_steps == ledger.conditional_evals == 0
    assert ledger.diagnostic_model_calls == ledger.decoder_calls == 0
    assert ledger.wall_clock_sec > 0 and ledger.peak_memory_mb > 0 and ledger.hardware["device"] == "cpu"
    assert not ledger.skip_final_corrector and ledger.skipped_correctors == 0
    record_property("ledger_" + solver.__name__, json.loads(json.dumps(ledger.export())))
    ledger.model_calls = 0
    assert context.ledger.model_calls == calls


def test_explicit_final_corrector_skip():
    def singular(state, time):
        if time == 0:
            raise ValueError("singular endpoint")
        return state / time

    context = EvaluationContext(singular)
    heun(context, STATE, sampling_grid(4), skip_final_corrector=True)
    ledger = context.ledger
    assert ledger.skip_final_corrector and ledger.skipped_correctors == 1
    assert ledger.model_calls == 7 and ledger.accepted_steps == 4
    with pytest.raises(ValueError, match="endpoint"):
        heun(EvaluationContext(singular), STATE, sampling_grid(4))
    with pytest.raises(ValueError, match="final"):
        heun(context, STATE, sampling_grid(4)[:-1], skip_final_corrector=True)


@pytest.mark.parametrize("packed", [False, True])
def test_cfg_counts_and_values(packed, record_property):
    batches = []

    def guided(state, time, conditional):
        batches.append(len(state))
        return state * time[:, None] + conditional[:, None] * 2.0

    context = EvaluationContext(guided, cfg_scale=1.5, packed=packed)
    times = STATE.new_tensor([0.3, 0.4, 0.7])
    result = context.velocity(STATE, times)
    torch.testing.assert_close(result, STATE * times[:, None] + 3.0)
    ledger = context.ledger
    assert batches == ([6] if packed else [3, 3])
    assert ledger.model_calls == len(batches)
    assert ledger.conditional_evals == ledger.unconditional_evals == 1
    assert ledger.sample_forward_equivalents == 2
    record_property("cfg_packed" if packed else "cfg_split", ledger.export())


def test_rejection_jvp_jacobian_and_decode():
    decoder = ToyNonlinearDecoder(torch.eye(2, dtype=STATE.dtype), STATE[0], 0.5)
    observed = []

    def field(state, time):
        observed.append(state.shape)
        return state * time

    context = EvaluationContext(field, decoder=decoder)
    context.velocity(STATE, TIME)
    context.record_step(accepted=False)
    euler(context, STATE, sampling_grid(1))
    kinematics(context, STATE, TIME)
    assert context.ledger.diagnostic_model_calls == 2
    velocity_jacobian(context, STATE, TIME)
    decompose_error(context, STATE, 1.1 * STATE)
    ledger = context.ledger
    assert ledger.model_calls == ledger.sample_forward_equivalents == len(observed) == 5
    assert ledger.diagnostic_model_calls == 3 and ledger.decoder_calls == 2 and ledger.decoder_jacobian_calls == 1
    assert ledger.accepted_steps == ledger.rejected_steps == 1


@pytest.mark.parametrize("operation", [euler, heun, kinematics, velocity_jacobian, decompose_error])
def test_context_cannot_be_bypassed(operation):
    def raw(state, time):
        pytest.fail("the unchecked field was called")

    class Uncounted(EvaluationContext):
        def velocity(self, state, time, **kwargs):
            return raw(state, time)

    for bypass in (raw, Uncounted(raw)):
        with pytest.raises(TypeError, match="EvaluationContext"):
            operation(bypass, STATE, sampling_grid(1))
    with pytest.raises(AttributeError):
        EvaluationContext(raw).velocity = raw
