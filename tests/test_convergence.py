"""Tests for convergence configuration and reporting contracts."""

import json
from pathlib import Path

import numpy as np
import pytest

import mepgl.launcher as launcher_module
from mepgl.convergence import ConvergenceCriteria, normalize_convergence
from mepgl.launcher import ConvergenceError, launch_simulation

CRITERIA = {
    "barrier_rtol": 1e-6,
    "barrier_atol": 1e-8,
    "path_rtol": 2e-6,
    "path_atol": 2e-8,
    "min_iterations": 2,
    "patience": 2,
}


def test_shared_convergence_configuration_is_broadcast() -> None:
    result = normalize_convergence(
        CRITERIA,
        max_iterations=np.array([5, 6]),
        frame_counts=np.array([3, 5]),
        fixed_endpoints=True,
    )

    assert result == (ConvergenceCriteria(**CRITERIA),) * 2


def test_per_stage_convergence_can_be_disabled() -> None:
    result = normalize_convergence(
        [None, CRITERIA],
        max_iterations=np.array([1, 5]),
        frame_counts=np.array([3, 5]),
        fixed_endpoints=True,
    )

    assert result == (None, ConvergenceCriteria(**CRITERIA))


@pytest.mark.parametrize(
    ("criteria", "match"),
    [
        ({**CRITERIA, "path_atol": 0, "path_rtol": 0}, "path tolerance"),
        ({**CRITERIA, "min_iterations": 5}, "exceeds the iteration limit"),
        ({**CRITERIA, "unknown": 1}, "unknown values"),
    ],
)
def test_invalid_convergence_configuration_is_rejected(criteria, match) -> None:
    with pytest.raises(ValueError, match=match):
        normalize_convergence(
            criteria,
            max_iterations=np.array([5]),
            frame_counts=np.array([3]),
            fixed_endpoints=True,
        )


def _solver_info(_solver):
    return {
        "version": "1.2.3",
        "precision": "single",
        "features": [
            "convergence-reporting",
            "fixed-endpoints",
            "max-iterations",
            "rectangular-grids",
        ],
    }


def _run_with_report(tmp_path: Path, monkeypatch, *, converged: bool):
    calls = []
    simulation_dir = tmp_path / "simulations" / "convergence-test"
    simulation_dir.mkdir(parents=True)
    monkeypatch.setattr(launcher_module, "get_solver_build_info", _solver_info)
    monkeypatch.setattr(launcher_module, "_installed_version", lambda: "1.2.3")

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        report_flag = args.index("--convergence-report")
        Path(args[report_flag + 1]).write_text(
            json.dumps(
                {
                    "converged": converged,
                    "termination_reason": (
                        "converged" if converged else "iteration_limit"
                    ),
                    "max_iterations": 5,
                    "iterations_completed": 3 if converged else 5,
                    "criteria": CRITERIA,
                    "final": None,
                    "history": [],
                }
            )
        )

    monkeypatch.setattr(launcher_module.subprocess, "run", fake_run)
    return calls


def test_launcher_forwards_criteria_and_aggregates_report(
    tmp_path: Path, monkeypatch
) -> None:
    calls = _run_with_report(tmp_path, monkeypatch, converged=True)

    launch_simulation(
        "convergence-test",
        np.array([3]),
        np.array([5]),
        np.array(["L"]),
        relaxation_steps=1,
        device_number=0,
        multicomponent=False,
        thin_film=False,
        double_precision=False,
        fixed_endpoints=True,
        solver="mepgl-solver-f32",
        convergence=CRITERIA,
        workdir=tmp_path,
    )

    args = calls[0][0]
    assert "--convergence" in args
    assert args[args.index("--patience") + 1] == "2"
    report = json.loads(
        (tmp_path / "simulations/convergence-test/convergence.json").read_text()
    )
    assert report["converged"] is True
    assert report["stages"][0]["criteria"] == CRITERIA
    assert report["stages"][0]["mode"] == "L"


def test_unconverged_stage_is_reported_before_failure(
    tmp_path: Path, monkeypatch
) -> None:
    _run_with_report(tmp_path, monkeypatch, converged=False)

    with pytest.raises(ConvergenceError, match="iteration_limit"):
        launch_simulation(
            "convergence-test",
            np.array([3]),
            np.array([5]),
            np.array(["L"]),
            relaxation_steps=1,
            device_number=0,
            multicomponent=False,
            thin_film=False,
            double_precision=False,
            fixed_endpoints=True,
            solver="mepgl-solver-f32",
            convergence=CRITERIA,
            workdir=tmp_path,
        )

    report_path = tmp_path / "simulations/convergence-test/convergence.json"
    assert json.loads(report_path.read_text())["converged"] is False
