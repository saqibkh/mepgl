#!/usr/bin/env python3

"""
Initializing code for string methods applied to 2D GL system.
"""

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys

import numpy as np

from mepgl_lib.launcher_utils import generate_init, launch_simulation

data_type = np.float32

# Parse input
parser = argparse.ArgumentParser(description="Initialization.")
parser.add_argument("config", nargs="?", default="config.py", help="simulation configuration file")
parser.add_argument("-ni", "--no-init", help="no initialization", action="store_true", dest="no_init")
parser.add_argument("-rc", "--reload-continue", help="reload and continue", action="store_true", dest="rel_cont")
parser.add_argument("--no-post", help="skip post-processing", action="store_true")
parser.add_argument(
    "--solver",
    help="path to the prebuilt MEPGL solver (default: ./mepgl-solver or $MEPGL_SOLVER)",
)
args = parser.parse_args()

config_path = os.path.abspath(args.config)
spec = importlib.util.spec_from_file_location("mepgl_user_config", config_path)
if spec is None or spec.loader is None:
    raise SystemExit(f"Could not load configuration from {config_path!r}")
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)

config_fields = (
    "F", "N", "a_1", "a_2", "ax", "ay", "b_1", "b_2", "comp_domain",
    "default_relaxation_step_number", "delta", "dev_number",
    "double_precision", "dx", "eta", "gamma", "h", "iterations", "m_xx_1",
    "m_xx_2", "m_yy_1", "m_yy_2", "modes", "multicomponent", "q_1", "q_2",
    "sc_domain", "simulation_name", "thin_film", "u_1", "u_2", "v_1", "v_2",
    "x", "y",
)
optional_config_defaults = {"dev_number": 0, "double_precision": False}
for name, value in optional_config_defaults.items():
    if not hasattr(config, name):
        setattr(config, name, value)
try:
    globals().update({name: getattr(config, name) for name in config_fields})
except AttributeError as error:
    raise SystemExit(f"Missing required configuration value: {error.name}") from error

solver = args.solver or os.environ.get("MEPGL_SOLVER", "./mepgl-solver")
if not (os.path.isfile(solver) or shutil.which(solver)):
    raise SystemExit(
        f"MEPGL solver not found at {solver!r}. Build it once with ./compile.sh "
        "using options that match this configuration."
    )

sim_data_dir = f"./simulations/{simulation_name}/"
print(f"Simulation name: {simulation_name}")

# Generate initial guess
if not (args.no_init or args.rel_cont):

    # Makes simulation directory and copy the config file
    os.makedirs(sim_data_dir, exist_ok=True)
    shutil.copy(config_path, f"{sim_data_dir}/config.py")
    try:
        shutil.copy(
            f"./batched_params.json",
            f"{sim_data_dir}/batched_params.json"
        )
    except:
        pass
        
    print("[*] Generating init files. ")
    print("Saving input data...    ", end="")
    generate_init(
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
        double_precision=double_precision,
    )
    print("done.")
    print("==> Initialization finished.")
    print("")

if args.rel_cont:    
    print("Reloading simulation data...   ", end="")
    shutil.rmtree(f"./simulations/{simulation_name}/input_data")
    shutil.copytree(f"./simulations/{simulation_name}/output_data", f"./simulations/{simulation_name}/input_data")
    print("done.")
    print("")

print("[*] Running simulation.")
#generate_launcher(simulation_name, F, iterations, modes)
launch_simulation(
    simulation_name,
    F,
    iterations,
    modes,
    N=N,
    dx=dx,
    relaxation_steps=default_relaxation_step_number,
    device_number=dev_number,
    multicomponent=multicomponent,
    thin_film=thin_film,
    double_precision=double_precision,
    solver=solver,
)

if not args.no_post:
    print("[*] Post processing.")
    subprocess.run(
        [sys.executable, "./post.py", "--simulation", str(simulation_name)],
        check=True,
    )
