"""Tests for the installed MEPGL command-line contract."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from mepgl.cli import _resolve_solver, app
from mepgl.launcher import SolverCompatibilityError, validate_solver_build


runner = CliRunner()


def test_top_level_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "run" in result.stdout
    assert "post" in result.stdout


def test_run_help_describes_working_directory() -> None:
    result = runner.invoke(app, ["run", "--help"])

    assert result.exit_code == 0
    assert "--workdir" in result.stdout
    assert "--solver" in result.stdout


def test_post_requires_a_simulation_name() -> None:
    result = runner.invoke(app, ["post"])

    assert result.exit_code != 0
    assert "simulation" in result.stderr.lower()


def test_explicit_solver_path_is_resolved(tmp_path: Path) -> None:
    solver = tmp_path / "mepgl-solver"
    solver.touch(mode=0o755)

    assert _resolve_solver(str(solver)) == solver.resolve()


def test_matching_solver_build_is_accepted() -> None:
    validate_solver_build(
        {
            "version": "3.0.0.dev0",
            "precision": "single",
            "components": "multi",
            "thin_film": False,
            "cuda_architectures": "89",
        },
        multicomponent=True,
        thin_film=False,
        double_precision=False,
        expected_version="3.0.0.dev0",
    )


def test_incompatible_solver_build_is_rejected() -> None:
    with pytest.raises(SolverCompatibilityError, match="precision='single'"):
        validate_solver_build(
            {
                "version": "3.0.0.dev0",
                "precision": "single",
                "components": "multi",
                "thin_film": False,
            },
            multicomponent=True,
            thin_film=False,
            double_precision=True,
            expected_version="3.0.0.dev0",
        )
