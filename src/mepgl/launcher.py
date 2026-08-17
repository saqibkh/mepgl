"""
Initializing code for mepgl.
"""

import importlib.metadata
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .convergence import normalize_convergence


class SolverCompatibilityError(RuntimeError):
    """Raised when the selected native solver does not match the frontend."""


class ConvergenceError(RuntimeError):
    """Raised when enabled convergence criteria are not satisfied."""


class SolverExecutionError(RuntimeError):
    """Raised when the native solver exits with a non-zero status."""


@dataclass(frozen=True)
class GridGeometry:
    """Geometry of a canonical ``(Ny, Nx)`` Cartesian mesh."""

    Nx: int
    Ny: int
    dx: float
    dy: float
    legacy_orientation: bool = False


def _axis_spacing(axis):
    """Return the uniform spacing of a coordinate axis, or raise if it is not uniform.

    The spacing comes from the full span rather than one adjacent difference,
    which loses precision to cancellation once the coordinates are much larger
    than the spacing. Stored coordinates carry a representation error
    proportional to their own magnitude, so the tolerance scales with the axis
    extent; genuine non-uniformity is O(spacing) and stays far above it. The
    solver applies the same rule in ``loadGridGeometry``.
    """
    axis = np.asarray(axis, dtype=np.float64) if axis.dtype.kind != "f" else axis
    start = float(axis[0])
    span = float(axis[-1]) - start
    spacing = span / (axis.size - 1)
    epsilon = float(np.finfo(axis.dtype).eps)
    tolerance = 32 * epsilon * max(1.0, abs(start) + abs(span))
    expected = start + spacing * np.arange(axis.size, dtype=np.float64)
    if not np.all(np.abs(axis.astype(np.float64) - expected) <= tolerance):
        raise ValueError("MEPGL requires a uniformly spaced Cartesian mesh")
    return spacing


def _grid_geometry(x, y):
    """Validate a Cartesian mesh and identify its spatial-axis ordering."""
    x = np.asarray(x)
    y = np.asarray(y)
    if x.ndim != 2 or y.ndim != 2 or x.shape != y.shape:
        raise ValueError("x and y must be two-dimensional arrays with equal shapes")
    if min(x.shape) < 2:
        raise ValueError("each grid direction must contain at least two points")

    canonical = np.allclose(x, x[:1, :]) and np.allclose(y, y[:, :1])
    legacy = np.allclose(x, x[:, :1]) and np.allclose(y, y[:1, :])
    if canonical == legacy:
        raise ValueError(
            "x and y must define a non-degenerate Cartesian mesh in either "
            "(Ny, Nx) or legacy (Nx, Ny) orientation"
        )

    if legacy:
        x = x.T
        y = y.T

    dx = _axis_spacing(x[0, :])
    dy = _axis_spacing(y[:, 0])
    if dx <= 0 or dy <= 0:
        raise ValueError("x and y coordinates must increase along their axes")

    Ny, Nx = x.shape
    return GridGeometry(
        Nx=Nx,
        Ny=Ny,
        dx=dx,
        dy=dy,
        legacy_orientation=legacy,
    )


def normalize_input_grid(input_dir, *, multicomponent):
    """Validate solver inputs and normalize legacy arrays to ``(Ny, Nx)``."""
    input_dir = Path(input_dir)
    x_path = input_dir / "x.npy"
    y_path = input_dir / "y.npy"
    x = np.load(x_path)
    y = np.load(y_path)
    grid = _grid_geometry(x, y)
    expected_shape = x.shape

    scalar_names = (
        "comp_domain",
        "sc_domain",
        "a_1",
        "b_1",
        "m_xx_1",
        "m_yy_1",
        "a_2",
        "b_2",
        "m_xx_2",
        "m_yy_2",
        "h",
    )
    frame_names = ["ax", "ay", "u_1", "v_1"]
    if multicomponent:
        frame_names.extend(("u_2", "v_2"))

    paths = [x_path, y_path]
    paths.extend(input_dir / f"{name}.npy" for name in scalar_names)
    for frame_dir in sorted(
        (path for path in input_dir.iterdir() if path.is_dir() and path.name.isdigit()),
        key=lambda path: int(path.name),
    ):
        paths.extend(frame_dir / f"{name}.npy" for name in frame_names)

    for path in paths:
        array = np.load(path)
        if array.shape != expected_shape:
            raise ValueError(
                f"{path} has shape {array.shape}; expected spatial shape {expected_shape}"
            )
        if grid.legacy_orientation:
            np.save(path, np.ascontiguousarray(array.T))

    return GridGeometry(grid.Nx, grid.Ny, grid.dx, grid.dy)


def _installed_version():
    try:
        return importlib.metadata.version("mepgl")
    except importlib.metadata.PackageNotFoundError:
        return None


def get_solver_build_info(solver):
    """Return build metadata reported by a MEPGL solver executable."""
    try:
        result = subprocess.run(
            [str(solver), "--build-info"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SolverCompatibilityError(
            f"Could not query build information from {Path(solver)}"
        ) from exc

    try:
        info = json.loads(result.stdout)
    except (json.JSONDecodeError, TypeError) as exc:
        raise SolverCompatibilityError(
            f"Solver {Path(solver)} returned invalid build information"
        ) from exc
    if not isinstance(info, dict):
        raise SolverCompatibilityError(
            f"Solver {Path(solver)} returned invalid build information"
        )
    return info


def validate_solver_build(
    info,
    *,
    double_precision,
    fixed_endpoints=False,
    convergence=False,
    expected_version=None,
):
    """Reject an incompatible solver or one missing a requested capability.

    Component count and thin-film selection are runtime choices the solver
    accepts from every build. Precision and version are build compatibility
    properties; optional native features are checked when requested.
    """
    expected = {
        "precision": "double" if double_precision else "single",
    }
    if expected_version is not None:
        expected["version"] = expected_version

    mismatches = [
        f"{name}={info.get(name)!r} (expected {value!r})"
        for name, value in expected.items()
        if info.get(name) != value
    ]
    features = info.get("features", [])
    if "max-iterations" not in features:
        mismatches.append("missing required feature 'max-iterations'")
    if "rectangular-grids" not in features:
        mismatches.append("missing required feature 'rectangular-grids'")
    if fixed_endpoints and "fixed-endpoints" not in features:
        mismatches.append("missing required feature 'fixed-endpoints'")
    if convergence and "convergence-reporting" not in features:
        mismatches.append("missing required feature 'convergence-reporting'")
    if mismatches:
        raise SolverCompatibilityError(
            "Incompatible mepgl-solver build: " + ", ".join(mismatches)
        )


def _load_stage_report(path):
    try:
        report = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SolverCompatibilityError(
            f"Solver did not produce a valid convergence report at {path}"
        ) from exc
    if not isinstance(report, dict):
        raise SolverCompatibilityError(
            f"Solver did not produce a valid convergence report at {path}"
        )
    expected_types = {
        "converged": bool,
        "termination_reason": str,
        "max_iterations": int,
        "iterations_completed": int,
        "history": list,
    }
    invalid = [
        name
        for name, expected_type in expected_types.items()
        if type(report.get(name)) is not expected_type
    ]
    if type(report.get("final")) not in (dict, type(None)):
        invalid.append("final")
    if invalid:
        raise SolverCompatibilityError(
            f"Solver convergence report has invalid fields: {', '.join(invalid)}"
        )
    return report


def _write_convergence_report(path, simulation_name, stages):
    enabled = [stage for stage in stages if stage["criteria"] is not None]
    converged = None if not enabled else all(stage["converged"] for stage in enabled)
    report = {
        "schema_version": 1,
        "simulation": str(simulation_name),
        "converged": converged,
        "stages": stages,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)


def launch_simulation(
    simulation_name,
    F,
    max_iterations,
    modes,
    *,
    relaxation_steps,
    device_number,
    multicomponent,
    thin_film,
    double_precision,
    fixed_endpoints,
    solver,
    convergence=None,
    workdir=".",
):
    """
    Launch the mepgl solver.
    """

    if not (len(F) == len(max_iterations) == len(modes)):
        raise ValueError("F, max_iterations, and modes must have the same length")
    stage_criteria = normalize_convergence(
        convergence,
        max_iterations=max_iterations,
        frame_counts=F,
        fixed_endpoints=fixed_endpoints,
    )
    convergence_requested = any(criteria is not None for criteria in stage_criteria)

    solver_info = get_solver_build_info(solver)
    validate_solver_build(
        solver_info,
        double_precision=double_precision,
        fixed_endpoints=fixed_endpoints,
        convergence=convergence_requested,
        expected_version=_installed_version(),
    )

    common_args = [
        str(solver),
        "--relaxation-steps",
        str(relaxation_steps),
        "--device",
        str(device_number),
    ]
    if multicomponent:
        common_args.append("--multicomponent")
    if thin_film:
        common_args.append("--thin-film")
    if double_precision:
        common_args.append("--double-precision")
    if fixed_endpoints:
        common_args.append("--fixed-endpoints")

    simulation_dir = Path(workdir).resolve() / "simulations" / str(simulation_name)
    convergence_report = simulation_dir / "convergence.json"
    convergence_report.unlink(missing_ok=True)
    stage_reports = []

    def run_stage(stage, *, frames_in, frames_out):
        criteria = stage_criteria[stage]
        args = common_args + [
            "--simname",
            str(simulation_name),
            "--mode",
            str(modes[stage]),
            "--Fin",
            str(frames_in),
            "--Fout",
            str(frames_out),
            "--max-iterations",
            str(max_iterations[stage]),
        ]
        stage_path = simulation_dir / f".convergence-stage-{stage}.json"
        if convergence_requested:
            stage_path.unlink(missing_ok=True)
            args.extend(["--convergence-report", str(stage_path)])
            if criteria is not None:
                args.extend(criteria.solver_args())

        # The solver reports the cause on its own streams, so surface the exit
        # status without a frontend traceback burying that message.
        try:
            subprocess.run(args, check=True, cwd=workdir)
        except subprocess.CalledProcessError as exc:
            raise SolverExecutionError(
                f"The solver failed during stage {stage} (mode {modes[stage]}) with "
                f"exit status {exc.returncode}; see the solver output above."
            ) from exc

        if not convergence_requested:
            return
        report = _load_stage_report(stage_path)
        stage_path.unlink(missing_ok=True)
        report.update(
            {
                "stage": stage,
                "mode": str(modes[stage]),
                "frames_in": int(frames_in),
                "frames_out": int(frames_out),
                "criteria": criteria.as_dict() if criteria is not None else None,
            }
        )
        stage_reports.append(report)
        _write_convergence_report(convergence_report, simulation_name, stage_reports)
        reason = report.get("termination_reason", "unknown")
        if reason == "user_stop" or (
            criteria is not None and not report.get("converged", False)
        ):
            raise ConvergenceError(
                f"Convergence stage {stage} ended with {reason!r}; "
                f"see {convergence_report}"
            )

    P = len(F)
    for i in range(P - 1):
        run_stage(i, frames_in=int(F[i]), frames_out=int(F[i + 1]))
        input_dir = os.path.join(workdir, "simulations", str(simulation_name), "input_data")
        output_dir = os.path.join(workdir, "simulations", str(simulation_name), "output_data")
        shutil.rmtree(input_dir)
        shutil.copytree(output_dir, input_dir)

    run_stage(P - 1, frames_in=int(F[-1]), frames_out=int(F[-1]))


# Init files


def generate_init(
    F,
    a_1,
    a_2,
    ax,
    ay,
    b_1,
    b_2,
    comp_domain,
    delta,
    eta,
    gamma,
    h,
    m_xx_1,
    m_xx_2,
    m_yy_1,
    m_yy_2,
    multicomponent,
    q_1,
    q_2,
    sc_domain,
    simulation_name,
    u_1,
    u_2,
    v_1,
    v_2,
    x,
    y,
    double_precision=False,
    workdir=".",
):

    if double_precision:
        data_type = np.float64
    else:
        data_type = np.float32

    sim_dir_name = os.path.join(workdir, "simulations", str(simulation_name))
    os.makedirs(sim_dir_name, exist_ok=True)

    input_dir = os.path.join(sim_dir_name, "input_data")

    if os.path.exists(input_dir):
        shutil.rmtree(input_dir)
    os.makedirs(input_dir, exist_ok=True)

    np.save(os.path.join(input_dir, "x.npy"), x.astype(data_type))
    np.save(os.path.join(input_dir, "y.npy"), y.astype(data_type))
    np.save(os.path.join(input_dir, "comp_domain.npy"), comp_domain.astype(np.int32))
    np.save(os.path.join(input_dir, "sc_domain.npy"), sc_domain.astype(np.int32))
    np.save(os.path.join(input_dir, "a_1.npy"), a_1.astype(data_type))
    np.save(os.path.join(input_dir, "b_1.npy"), b_1.astype(data_type))
    np.save(os.path.join(input_dir, "m_xx_1.npy"), m_xx_1.astype(data_type))
    np.save(os.path.join(input_dir, "m_yy_1.npy"), m_yy_1.astype(data_type))
    np.save(os.path.join(input_dir, "a_2.npy"), a_2.astype(data_type))
    np.save(os.path.join(input_dir, "b_2.npy"), b_2.astype(data_type))
    np.save(os.path.join(input_dir, "m_xx_2.npy"), m_xx_2.astype(data_type))
    np.save(os.path.join(input_dir, "m_yy_2.npy"), m_yy_2.astype(data_type))
    np.save(os.path.join(input_dir, "h.npy"), h.astype(data_type))

    q = np.array([q_1, q_2, eta, gamma, delta])
    np.save(os.path.join(input_dir, "q.npy"), q.astype(data_type))

    for n in range(F[0]):
        frame_dir = os.path.join(input_dir, str(n))
        os.makedirs(frame_dir, exist_ok=True)
        np.save(os.path.join(frame_dir, "ax.npy"), ax[n].astype(data_type))
        np.save(os.path.join(frame_dir, "ay.npy"), ay[n].astype(data_type))
        np.save(os.path.join(frame_dir, "u_1.npy"), u_1[n].astype(data_type))
        np.save(os.path.join(frame_dir, "v_1.npy"), v_1[n].astype(data_type))

        if multicomponent:
            np.save(os.path.join(frame_dir, "u_2.npy"), u_2[n].astype(data_type))
            np.save(os.path.join(frame_dir, "v_2.npy"), v_2[n].astype(data_type))

    normalize_input_grid(input_dir, multicomponent=multicomponent)
