#!/usr/bin/env python3

"""
Real time plotter for mepgl.

Follows the free-energy trace a running solver refreshes every outer iteration:

    rtanim.py <simulation-name> [--workdir DIR]
"""

import argparse
from importlib.resources import files
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("simulation", help="Name of the running simulation")
parser.add_argument(
    "--workdir",
    type=Path,
    default=Path("."),
    help="Working directory containing simulations/ (default: the current directory)",
)
arguments = parser.parse_args()
energy_path = arguments.workdir / "simulations" / arguments.simulation / "energy.csv"

plt.style.use(str(files("mepgl").joinpath("mepgl.mplstyle")))

history_N = 30
fn_history = np.zeros(history_N)

# Create axis
fig, ax = plt.subplots(figsize=(4, 3), dpi = 200)

line, = ax.plot([], [], "-+")
ax.set_xlabel(r"$s$")
ax.set_ylabel(r"$F(s)$")
fig.canvas.manager.set_window_title(f"mepgl: {arguments.simulation}")

axin = ax.inset_axes([0.80, 0.80, 0.20, 0.20])
linein, = axin.plot(np.arange(history_N), fn_history, "-")

# Create empty variable
e = np.array([])
deltaFn = 0
deltaFe = 0

def update_frame(frame):
    global e, fn_history

    # Try to read new data
    try:
        e_new = np.loadtxt(energy_path, delimiter=",")
    except (OSError, ValueError):
        e_new = None
    
    # Save data if succesfully loaded
    if e_new is not None:
        e = e_new
        deltaFn = np.max(e - e[0])
        deltaFe = np.max(e - e[-1])
        fn_history = np.roll(fn_history, -1)
        fn_history[-1] = deltaFn
    
    # Update plot
    x = np.linspace(0, 1, e.shape[0])
    line.set_data(x, e)
    ax.set_title(rf"$\Delta F_n =${deltaFn:.6}     $\Delta F_e =${deltaFe:.6}")
    
    linein.set_data(np.arange(history_N), fn_history)
    axin.set_ylim(np.min(fn_history)*0.95, np.max(fn_history)*1.05)

    fig.gca().relim()
    fig.gca().autoscale_view()
    return (line,)


animation = FuncAnimation(fig, update_frame, interval=1000)

plt.show()
