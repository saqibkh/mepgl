"""Installed command-line interface for MEPGL."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import runpy
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer

from .launcher import (
    ConvergenceError,
    SolverCompatibilityError,
    SolverExecutionError,
    generate_init,
    launch_simulation,
    normalize_input_grid,
)

app = typer.Typer(
    help="Minimum-energy paths in Ginzburg-Landau models",
    no_args_is_help=True,
    add_completion=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)


CONFIG_FIELDS = (
    "F", "a_1", "a_2", "ax", "ay", "b_1", "b_2", "comp_domain", "convergence",
    "default_relaxation_step_number", "delta", "dev_number",
    "double_precision", "eta", "fixed_endpoints", "gamma", "h",
    "max_iterations", "m_xx_1",
    "m_xx_2", "m_yy_1", "m_yy_2", "modes", "multicomponent", "q_1", "q_2",
    "sc_domain", "simulation_name", "thin_film", "u_1", "u_2", "v_1", "v_2",
    "x", "y",
)
OPTIONAL_CONFIG_DEFAULTS = {
    "convergence": None,
    "dev_number": 0,
    "double_precision": False,
    "fixed_endpoints": False,
}


def _version() -> str:
    try:
        return importlib.metadata.version("mepgl")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _load_config(path: Path):
    spec = importlib.util.spec_from_file_location("mepgl_user_config", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load configuration from {str(path)!r}")
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    has_max_iterations = hasattr(config, "max_iterations")
    has_legacy_iterations = hasattr(config, "iterations")
    if has_max_iterations and has_legacy_iterations:
        raise SystemExit(
            "Configuration must not define both max_iterations and legacy iterations"
        )
    if has_legacy_iterations:
        config.max_iterations = config.iterations
    for name, value in OPTIONAL_CONFIG_DEFAULTS.items():
        if not hasattr(config, name):
            setattr(config, name, value)
    for name in CONFIG_FIELDS:
        if not hasattr(config, name):
            raise SystemExit(f"Missing required configuration value: {name}")
    return config


def _solver_variant_name(double_precision: bool) -> str:
    return "mepgl-solver-f64" if double_precision else "mepgl-solver-f32"


def _resolve_solver(requested: str | None, *, double_precision: bool = False) -> Path:
    variant = _solver_variant_name(double_precision)
    candidates = []
    if requested:
        candidates.append(requested)
    elif os.environ.get("MEPGL_SOLVER"):
        candidates.append(os.environ["MEPGL_SOLVER"])
    else:
        installed = shutil.which(variant)
        if installed:
            candidates.append(installed)
        candidates.append(
            str(
                Path(__file__).resolve().parents[2]
                / "solver"
                / "build"
                / "cmake"
                / "release"
                / variant
            )
        )

    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return path.resolve()
        executable = shutil.which(candidate)
        if executable:
            return Path(executable).resolve()

    if requested:
        source = requested
    elif os.environ.get("MEPGL_SOLVER"):
        source = "$MEPGL_SOLVER"
    else:
        source = "PATH"
    raise SystemExit(
        f"MEPGL {variant} solver not found via {source}. Install the complete "
        "package, add mepgl-solver-f32/mepgl-solver-f64 to PATH, or pass --solver PATH."
    )


@contextmanager
def _working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _postprocess(simulation: str, workdir: Path, *, plots: bool = False) -> None:
    previous_argv = sys.argv
    sys.argv = ["mepgl post", "--simulation", simulation]
    if plots:
        sys.argv.append("--plots")
    try:
        with _working_directory(workdir):
            runpy.run_module("mepgl.postprocess", run_name="__main__")
    finally:
        sys.argv = previous_argv


def _run_workflow(
    config_file: Path,
    workdir_path: Path,
    no_init: bool,
    reload_continue: bool,
    no_post: bool,
    plots: bool,
    requested_solver: Path | None,
) -> None:
    config_path = config_file.expanduser().resolve()
    if not config_path.is_file():
        raise SystemExit(f"Configuration file not found: {config_path}")
    if no_post and plots:
        raise SystemExit("--plots cannot be combined with --no-post")
    workdir = workdir_path.expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    config = _load_config(config_path)
    solver = _resolve_solver(
        str(requested_solver) if requested_solver else None,
        double_precision=config.double_precision,
    )

    simulation_dir = workdir / "simulations" / str(config.simulation_name)
    print(f"Simulation name: {config.simulation_name}")

    if not (no_init or reload_continue):
        simulation_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(config_path, simulation_dir / "config.py")

        print("[*] Generating init files.")
        print("Saving input data...    ", end="")
        generate_init(
            config.F, config.a_1, config.a_2, config.ax, config.ay,
            config.b_1, config.b_2, config.comp_domain, config.delta,
            config.eta, config.gamma, config.h, config.m_xx_1, config.m_xx_2,
            config.m_yy_1, config.m_yy_2, config.multicomponent, config.q_1,
            config.q_2, config.sc_domain, config.simulation_name, config.u_1,
            config.u_2, config.v_1, config.v_2, config.x, config.y,
            double_precision=config.double_precision, workdir=str(workdir),
        )
        print("done.\n==> Initialization finished.\n")

    if reload_continue:
        print("Reloading simulation data...   ", end="")
        input_dir = simulation_dir / "input_data"
        output_dir = simulation_dir / "output_data"
        if not output_dir.is_dir():
            raise SystemExit(f"Simulation output not found: {output_dir}")
        if input_dir.exists():
            shutil.rmtree(input_dir)
        shutil.copytree(output_dir, input_dir)
        print("done.\n")

    print("[*] Running simulation.")
    try:
        normalize_input_grid(
            simulation_dir / "input_data", multicomponent=config.multicomponent
        )
        launch_simulation(
            config.simulation_name, config.F, config.max_iterations, config.modes,
            relaxation_steps=config.default_relaxation_step_number,
            device_number=config.dev_number, multicomponent=config.multicomponent,
            thin_film=config.thin_film, double_precision=config.double_precision,
            fixed_endpoints=config.fixed_endpoints,
            solver=str(solver), convergence=config.convergence, workdir=str(workdir),
        )
    except (
        ConvergenceError,
        SolverCompatibilityError,
        SolverExecutionError,
        ValueError,
    ) as exc:
        raise SystemExit(str(exc)) from exc

    if not no_post:
        print("[*] Post processing.")
        _postprocess(str(config.simulation_name), workdir, plots=plots)


def _post_workflow(simulation: str, workdir_path: Path, *, plots: bool = False) -> None:
    workdir = workdir_path.expanduser().resolve()
    config_path = workdir / "simulations" / simulation / "config.py"
    if not config_path.is_file():
        raise SystemExit(f"Simulation configuration not found: {config_path}")
    _postprocess(simulation, workdir, plots=plots)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"mepgl {_version()}")
        raise typer.Exit()


@app.callback()
def cli(
    version: Annotated[
        bool | None,
        typer.Option("--version", callback=_version_callback, is_eager=True),
    ] = None,
) -> None:
    """Minimum-energy paths in Ginzburg-Landau models."""


@app.command("run")
def run_command(
    config: Annotated[Path, typer.Argument(help="Simulation configuration file")] = Path("config.py"),
    workdir: Annotated[
        Path, typer.Option(help="Working directory containing simulations/")
    ] = Path("."),
    no_init: Annotated[bool, typer.Option("-ni", "--no-init")] = False,
    reload_continue: Annotated[
        bool, typer.Option("-rc", "--reload-continue")
    ] = False,
    no_post: Annotated[bool, typer.Option("--no-post")] = False,
    plots: Annotated[
        bool,
        typer.Option("--plots", help="Generate plots during post-processing"),
    ] = False,
    solver: Annotated[
        Path | None,
        typer.Option(help="Path to a compatible mepgl-solver-f32/mepgl-solver-f64"),
    ] = None,
) -> None:
    """Run a simulation configuration."""
    _run_workflow(config, workdir, no_init, reload_continue, no_post, plots, solver)


@app.command("post")
def post_command(
    simulation: Annotated[str, typer.Argument(help="Simulation name")],
    workdir: Annotated[
        Path, typer.Option(help="Working directory containing simulations/")
    ] = Path("."),
    plots: Annotated[
        bool,
        typer.Option("--plots", help="Generate plots from the processed results"),
    ] = False,
) -> None:
    """Post-process a completed simulation."""
    _post_workflow(simulation, workdir, plots=plots)


def main(argv: list[str] | None = None) -> None:
    app(args=argv, prog_name="mepgl")
