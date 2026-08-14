"""
Initializing code for mepgl.
"""

import importlib.metadata
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np


class SolverCompatibilityError(RuntimeError):
    """Raised when the selected native solver does not match the frontend."""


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
    if fixed_endpoints and "fixed-endpoints" not in info.get("features", []):
        mismatches.append("missing required feature 'fixed-endpoints'")
    if mismatches:
        raise SolverCompatibilityError(
            "Incompatible mepgl-solver build: " + ", ".join(mismatches)
        )

def launch_simulation(
    simulation_name,
    F,
    iterations,
    modes,
    *,
    N,
    dx,
    relaxation_steps,
    device_number,
    multicomponent,
    thin_film,
    double_precision,
    fixed_endpoints,
    solver,
    workdir=".",
):
    """
    Launch the mepgl solver.
    """

    solver_info = get_solver_build_info(solver)
    validate_solver_build(
        solver_info,
        double_precision=double_precision,
        fixed_endpoints=fixed_endpoints,
        expected_version=_installed_version(),
    )

    common_args = [
        str(solver),
        "--N",
        str(N),
        "--dx",
        str(dx),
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

    P = F.shape[0]
    for i in range(P - 1):
        subprocess.run(
            common_args
            + [
                "--simname",
                str(simulation_name),
                "--mode",
                str(modes[i]),
                "--Fin",
                str(F[i]),
                "--Fout",
                str(F[i + 1]),
                "--iterations",
                str(iterations[i]),
            ],
            check=True,
            cwd=workdir,
        )
        input_dir = os.path.join(workdir, "simulations", str(simulation_name), "input_data")
        output_dir = os.path.join(workdir, "simulations", str(simulation_name), "output_data")
        shutil.rmtree(input_dir)
        shutil.copytree(output_dir, input_dir)

    subprocess.run(
        common_args
        + [
            "--simname",
            str(simulation_name),
            "--mode",
            str(modes[-1]),
            "--Fin",
            str(F[-1]),
            "--Fout",
            str(F[-1]),
            "--iterations",
            str(iterations[-1]),
        ],
        check=True,
        cwd=workdir,
    )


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
