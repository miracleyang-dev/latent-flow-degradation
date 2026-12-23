import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import scipy
import torch
from scipy.integrate import solve_ivp

from latentbench.accounting import EvaluationContext
from latentbench.analytic_fields import GaussianMixture
from latentbench.interpolants import sampling_grid
from latentbench.reproducibility import environment_metadata
from latentbench.solvers import euler, heun

DTYPE = torch.float64
STEPS = (64, 128, 256, 512)
BOUNDS = {"euler": (0.95, 1.05), "heun": (1.95, 2.05)}
REFERENCE_RTOL = 2e-13
REFERENCE_ATOL = 1e-14
REFERENCE_AGREEMENT = 2e-11


class VerificationReport:
    def __init__(self):
        self.warnings = Counter()

    def pytest_warning_recorded(self, warning_message):
        key = (warning_message.category.__name__, str(warning_message.message))
        self.warnings[key] += 1

    def pytest_sessionfinish(self, session, exitstatus):
        root = Path(session.config.rootpath)
        terminal = session.config.pluginmanager.get_plugin("terminalreporter")
        if terminal is None:
            return
        stats = terminal.stats
        cases = [case for status in ("passed", "failed", "error", "skipped") for case in stats.get(status, [])]
        selected = {Path(case.nodeid.split("::")[0]).name for case in cases}
        expected = {path.name for path in (root / "tests").glob("test_*.py")
                    if not path.name.startswith(("test_l1_", "test_cuda_"))}
        if len(expected) < 8 or selected != expected or stats.get("deselected"):
            return
        properties = {key: value for case in cases for key, value in case.user_properties}
        orders = {key: properties.pop(key) for key in list(properties) if key.startswith("order_")}
        sources = sorted([*root.glob("src/latentbench/*.py"), *root.glob("tests/*.py"), root / "pyproject.toml"])
        files = {
            path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources
        }
        counts = {name: len(stats.get(name, [])) for name in ("passed", "failed", "error", "skipped", "xfailed", "xpassed")}
        success = exitstatus == 0 and counts["passed"] == session.testscollected and len(orders) == 3
        tolerances = {
            label: {key: value for key, value in data.items() if key.endswith(("atol", "_limit"))}
            for label, data in properties.items() if isinstance(data, dict)
        }
        report = {
            "status": "passed" if success else "incomplete_or_failed",
            "pytest": {
                "exit_code": int(exitstatus), "collected": session.testscollected, **counts,
                "warnings": sum(self.warnings.values()), "modules": sorted(selected),
                "warning_summary": [
                    {"category": category, "message": message, "count": count}
                    for (category, message), count in sorted(self.warnings.items())
                ],
            },
            "environment": {**environment_metadata(root), "scipy": scipy.__version__, "pytest": pytest.__version__},
            "dtype": str(DTYPE),
            "tolerances": {
                "order": BOUNDS, "reference_rtol": REFERENCE_RTOL, "reference_atol": REFERENCE_ATOL,
                "reference_agreement": REFERENCE_AGREEMENT,
                **{label: values for label, values in tolerances.items() if values},
            },
            "convergence": orders,
            "measurements": properties,
            "sha256": files,
        }
        output = root / "outputs"
        output.mkdir(exist_ok=True)
        target = output / "l0_verification_report.json"
        target.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        lines = [
            f"# L0 CPU 收敛报告 · {report['status']}", "",
            "反向积分 1 → 0，float64。误差为终点向量的二范数；斜率由 log(误差) 对 log(h) 最小二乘拟合。",
            "", "| 速度场 | 方法 | " + " | ".join(f"h=1/{count}" for count in STEPS) + " | 斜率 | 验收区间 |",
            "|---|---|" + "---:|" * (len(STEPS) + 2),
        ]
        for key, case in orders.items():
            for method, limits in BOUNDS.items():
                errors = " | ".join(f"{row[method]:.7e}" for row in case["errors"])
                lines.append(f"| {key[6:]} | {method} | {errors} | {case['slopes'][method]:.6f} | {limits} |")
        (output / "l0_convergence.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture(scope="module", autouse=True)
def register_report(pytestconfig):
    pytestconfig.pluginmanager.register(VerificationReport())


@pytest.mark.parametrize("solver", [euler, heun])
def test_constant_exact_and_signed(solver):
    initial = torch.tensor([[1.5, -0.5]], dtype=DTYPE)
    drift = torch.tensor([[-0.25, 0.75]], dtype=DTYPE)
    context = EvaluationContext(lambda state, time: drift)
    assert torch.equal(solver(context, initial, sampling_grid(1)), initial - drift)
    assert torch.equal(solver(context, initial, sampling_grid(1).flip(0)), initial + drift)
    grid = torch.tensor([1.0, 0.75, 0.125, 0.0], dtype=DTYPE)
    assert torch.equal(solver(context, initial, grid), initial - drift)


def gmm_reference(field, initial, method):
    context = EvaluationContext(field)

    def rhs(time, vector):
        state = torch.from_numpy(vector).view_as(initial)
        return context.velocity(state, state.new_tensor(time)).flatten().numpy()

    result = solve_ivp(rhs, (1.0, 0.0), initial.flatten().numpy(), method=method,
                       rtol=REFERENCE_RTOL, atol=REFERENCE_ATOL)
    assert result.success and result.t[-1] == 0.0
    assert result.nfev == context.ledger.model_calls
    return torch.from_numpy(result.y[:, -1]).view_as(initial), result.nfev


@pytest.mark.parametrize("name", ["linear", "nonlinear", "gmm"])
def test_empirical_order(name, record_property):
    initial = torch.tensor([[0.85, 0.40]], dtype=DTYPE)
    reference_info = {"method": "analytic"}
    if name == "linear":
        def field(state, time):
            return time * state

        reference = initial * np.exp(-0.5)
    elif name == "nonlinear":
        def field(state, time):
            return (0.65 + 0.25 * time) * state.square()

        reference = initial / (1 + 0.775 * initial)
    else:
        field = GaussianMixture(
            initial.new_tensor([0.4, 0.6]), initial.new_tensor([[-0.8, 0.45], [0.9, -0.4]]),
            initial.new_tensor([[[0.75, 0.12], [0.12, 1.1]], [[1.2, -0.20], [-0.20, 0.8]]]),
        )
        reference, calls = gmm_reference(field, initial, "DOP853")
        cross_check, extra_calls = gmm_reference(field, initial, "RK45")
        difference = torch.linalg.vector_norm(reference - cross_check).item()
        assert difference < REFERENCE_AGREEMENT
        reference_info = {"method": "DOP853", "calls": calls, "RK45_calls": extra_calls, "agreement": difference}
    rows = []
    for count in STEPS:
        row = {"steps": count, "h": 1 / count}
        for solver in (euler, heun):
            context = EvaluationContext(field)
            terminal = solver(context, initial, sampling_grid(count))
            row[solver.__name__] = torch.linalg.vector_norm(terminal - reference).item()
            assert context.ledger.model_calls == count * (1 if solver is euler else 2)
        rows.append(row)
    slopes = {}
    for method in BOUNDS:
        errors = np.array([row[method] for row in rows])
        assert np.all(errors > 0) and np.all(np.diff(errors) < 0)
        slopes[method] = float(np.polyfit(-np.log(STEPS), np.log(errors), 1)[0])
    record_property(f"order_{name}", {
        "initial": initial.tolist(), "reference": reference.tolist(), "reference_info": reference_info,
        "errors": rows, "slopes": slopes,
    })
    for method, (lower, upper) in BOUNDS.items():
        assert lower <= slopes[method] <= upper, (name, method, slopes, rows)
    if name == "linear":
        assert rows[-1]["euler"] < 2e-3 and rows[-1]["heun"] < 1e-6
