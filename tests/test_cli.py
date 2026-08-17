"""Tests for the installed MEPGL command-line contract."""

import re
import sys
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import mepgl.cli as cli_module
import mepgl.launcher as launcher_module
from mepgl.cli import CONFIG_FIELDS, _load_config, _resolve_solver, app
from mepgl.launcher import (
    SolverCompatibilityError,
    launch_simulation,
    validate_solver_build,
)

runner = CliRunner()
ANSI_STYLE = re.compile(r"\x1b\[[0-9;]*m")


def test_top_level_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "run" in result.stdout
    assert "post" in result.stdout


def test_run_help_describes_working_directory() -> None:
    result = runner.invoke(app, ["run", "--help"])

    assert result.exit_code == 0
    help_text = ANSI_STYLE.sub("", result.stdout)
    assert "--workdir" in help_text
    assert "--solver" in help_text
    assert "--plots" in help_text
    assert "--no-plots" not in help_text


def test_post_help_exposes_plot_opt_in() -> None:
    result = runner.invoke(app, ["post", "--help"])

    assert result.exit_code == 0
    help_text = ANSI_STYLE.sub("", result.stdout)
    assert "--plots" in help_text
    assert "--no-plots" not in help_text


def test_optional_configuration_values_have_compatible_defaults(tmp_path: Path) -> None:
    optional = {"convergence", "dev_number", "double_precision", "fixed_endpoints"}
    config_path = tmp_path / "config.py"
    config_path.write_text(
        "\n".join(f"{name} = None" for name in CONFIG_FIELDS if name not in optional)
    )
    config = _load_config(config_path)

    assert config.fixed_endpoints is False
    assert config.convergence is None


def test_legacy_iterations_configuration_is_normalized(tmp_path: Path) -> None:
    optional = {"convergence", "dev_number", "double_precision", "fixed_endpoints"}
    config_path = tmp_path / "config.py"
    assignments = [
        f"{name} = None"
        for name in CONFIG_FIELDS
        if name not in optional | {"max_iterations"}
    ]
    assignments.append("iterations = [7]")
    config_path.write_text("\n".join(assignments))

    config = _load_config(config_path)

    assert config.max_iterations == [7]


def test_config_rejects_both_iteration_limit_names(tmp_path: Path) -> None:
    optional = {"convergence", "dev_number", "double_precision", "fixed_endpoints"}
    config_path = tmp_path / "config.py"
    assignments = [
        f"{name} = None" for name in CONFIG_FIELDS if name not in optional
    ]
    assignments.append("iterations = [7]")
    config_path.write_text("\n".join(assignments))

    with pytest.raises(SystemExit, match="must not define both"):
        _load_config(config_path)


def test_post_requires_a_simulation_name() -> None:
    result = runner.invoke(app, ["post"])

    assert result.exit_code != 0
    assert "simulation" in result.stderr.lower()


@pytest.mark.parametrize("plots", [False, True])
def test_postprocess_forwards_only_the_plot_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plots: bool
) -> None:
    forwarded_argv = []

    def fake_run_module(*_args, **_kwargs):
        forwarded_argv.append(sys.argv.copy())

    monkeypatch.setattr(cli_module.runpy, "run_module", fake_run_module)

    cli_module._postprocess("sample", tmp_path, plots=plots)

    assert forwarded_argv == [
        ["mepgl post", "--simulation", "sample"] + (["--plots"] if plots else [])
    ]


def test_explicit_solver_path_is_resolved(tmp_path: Path) -> None:
    solver = tmp_path / "mepgl-solver-f32"
    solver.touch(mode=0o755)

    assert _resolve_solver(str(solver)) == solver.resolve()


def test_resolver_picks_single_precision_variant_from_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    solver = tmp_path / "mepgl-solver-f32"
    solver.touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("MEPGL_SOLVER", raising=False)

    assert _resolve_solver(None, double_precision=False) == solver.resolve()


def test_resolver_picks_double_precision_variant_from_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    solver = tmp_path / "mepgl-solver-f64"
    solver.touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("MEPGL_SOLVER", raising=False)

    assert _resolve_solver(None, double_precision=True) == solver.resolve()


def test_resolver_reports_the_missing_variant_name(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="mepgl-solver-f64"):
        _resolve_solver(str(tmp_path / "missing-solver"), double_precision=True)


def test_matching_solver_build_is_accepted() -> None:
    validate_solver_build(
        {
            "version": "1.2.3",
            "precision": "single",
            "cuda_architectures": "89",
            "features": ["max-iterations", "rectangular-grids"],
        },
        double_precision=False,
        expected_version="1.2.3",
    )


def test_incompatible_solver_build_is_rejected() -> None:
    with pytest.raises(SolverCompatibilityError, match="precision='single'"):
        validate_solver_build(
            {
                "version": "1.2.3",
                "precision": "single",
                "features": ["max-iterations", "rectangular-grids"],
            },
            double_precision=True,
            expected_version="1.2.3",
        )


def test_solver_without_fixed_endpoint_support_is_rejected() -> None:
    with pytest.raises(SolverCompatibilityError, match="fixed-endpoints"):
        validate_solver_build(
            {
                "version": "1.2.3",
                "precision": "single",
                "features": ["max-iterations", "rectangular-grids"],
            },
            double_precision=False,
            fixed_endpoints=True,
            expected_version="1.2.3",
        )


def test_solver_without_rectangular_grid_support_is_rejected() -> None:
    with pytest.raises(SolverCompatibilityError, match="rectangular-grids"):
        validate_solver_build(
            {
                "version": "1.2.3",
                "precision": "single",
                "features": ["fixed-endpoints", "max-iterations"],
            },
            double_precision=False,
            expected_version="1.2.3",
        )


def test_solver_without_convergence_support_is_rejected() -> None:
    with pytest.raises(SolverCompatibilityError, match="convergence-reporting"):
        validate_solver_build(
            {
                "version": "1.2.3",
                "precision": "single",
                "features": ["fixed-endpoints", "max-iterations", "rectangular-grids"],
            },
            double_precision=False,
            convergence=True,
            expected_version="1.2.3",
        )


def test_solver_without_max_iteration_support_is_rejected() -> None:
    with pytest.raises(SolverCompatibilityError, match="max-iterations"):
        validate_solver_build(
            {
                "version": "1.2.3",
                "precision": "single",
                "features": ["fixed-endpoints", "rectangular-grids"],
            },
            double_precision=False,
            expected_version="1.2.3",
        )


@pytest.mark.parametrize(
    ("fixed_endpoints", "flag_expected"),
    [(False, False), (True, True)],
)
def test_launcher_forwards_fixed_endpoint_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fixed_endpoints: bool,
    flag_expected: bool,
) -> None:
    calls = []
    monkeypatch.setattr(
        launcher_module,
        "get_solver_build_info",
        lambda _solver: {
            "version": "1.2.3",
            "precision": "single",
            "features": ["fixed-endpoints", "max-iterations", "rectangular-grids"],
        },
    )
    monkeypatch.setattr(launcher_module, "_installed_version", lambda: "1.2.3")
    monkeypatch.setattr(
        launcher_module.subprocess,
        "run",
        lambda args, **kwargs: calls.append((args, kwargs)),
    )

    launch_simulation(
        "fixed-endpoint-test",
        np.array([3]),
        np.array([1]),
        np.array(["L"]),
        relaxation_steps=1,
        device_number=0,
        multicomponent=False,
        thin_film=False,
        double_precision=False,
        fixed_endpoints=fixed_endpoints,
        solver="mepgl-solver-f32",
        workdir=tmp_path,
    )

    assert len(calls) == 1
    assert ("--fixed-endpoints" in calls[0][0]) is flag_expected
    assert not {"--Nx", "--Ny", "--dx", "--dy"}.intersection(calls[0][0])
