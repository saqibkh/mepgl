#!/usr/bin/env python3
import numpy as np

from mepgl.builder import StringBuilder

# GPU number and precision
dev_number = 0
double_precision = False

# Same single-component, straight-edge vortex-entry setup as
# single_component_vortex_entry.py, but split into two stages to demonstrate a multistage
# simulation. `F`, `max_iterations`, and `modes` all carry one entry per stage:
# `mepgl run` executes them in order, feeding each stage's output frames back
# in as the next stage's input.
simulation_name = "multistep_vortex_entry"

# Stage 0 ("M"): relax only the vector potential against the fixed initial
# order parameter, settling the electromagnetic field before the path moves.
# Stage 1 ("L"): relax the full path with linear-spline frame redistribution,
# same as single_component_vortex_entry.py. Frame count is unchanged across the boundary.
F = np.array([41, 41])
max_iterations = np.array([15, 150])
modes = np.array(["M", "L"])

# Per-stage criteria: the Maxwell warm-up is a fixed, short field relaxation, so
# it runs to its own limit with convergence off. Only the string stage is tested,
# with tolerances above the reparameterization limit cycle described in
# single_component_vortex_entry.py.
convergence = [
    None,
    {
        "barrier_rtol": 2e-3,
        "barrier_atol": 1e-6,
        "path_rtol": 3e-2,
        "path_atol": 1e-6,
        "min_iterations": 25,
        "patience": 5,
    },
]

default_relaxation_step_number = 20

multicomponent = False
thin_film = False

########################################################################

N = 201
L = 8

x_lim = [-L / 2, L / 2]
y_lim = [-L / 2, L / 2]

builder = StringBuilder(
    F[0],
    Nx=N,
    Ny=N,
    x_lim=x_lim,
    y_lim=y_lim,
    multicomponent=multicomponent,
)

x, y = builder.x, builder.y
dx = builder.x_ax[1] - builder.x_ax[0]

comp_domain, sc_domain = builder.get_domain_matrices()

########################## Superconductive parameters definition

# Same conversion as single_component_vortex_entry.py: the paper's kappa maps
# to m = kappa^2/4,
# q = -kappa/2, with a=-1, b=1, and h measured in units of H_c.
kappa = 2.0
q_1 = -kappa / 2
a_1 = -1.0
b_1 = 1.0
m_xx_1 = kappa**2 / 4
m_yy_1 = kappa**2 / 4

q_2 = -1.0
a_2 = -1.0
b_2 = 1.0
m_xx_2 = 1.0
m_yy_2 = 1.0

eta = +0.00
gamma = +0.00
delta = +0.00

h_z = 0.6

####################
ones_mask = np.ones((N, N), dtype=float)

a_1 *= ones_mask
b_1 *= ones_mask
m_xx_1 *= ones_mask
m_yy_1 *= ones_mask

a_2 *= ones_mask
b_2 *= ones_mask
m_xx_2 *= ones_mask
m_yy_2 *= ones_mask

h = h_z * comp_domain

#############################################################################################

psi0_1 = np.mean(np.sqrt(-a_1 / b_1))
psi0_2 = np.mean(np.sqrt(-a_2 / b_2))

if eta != 0:
    if delta != 0:
        theta_12 = np.arccos(-eta / delta * psi0_1 * psi0_2 / 2)
    else:
        theta_12 = -np.pi
else:
    if delta != 0:
        theta_12 = np.pi / 2
    else:
        theta_12 = 0

builder.add_phase_diff(lambda x, y: theta_12)

xv = np.linspace(L / 2 + 4.0, 0.0, F[0])
yv = np.zeros(F[0])
winding = -np.ones(F[0])

builder.add_vortex(xv, yv, winding, component=1)

u_1, v_1, u_2, v_2 = builder.generate_matter_fields(
    psi_abs_1=psi0_1, psi_abs_2=psi0_2, noise=0.0
)

builder.B_z = h_z
ax, ay = builder.generate_vector_potential(gauge="symmetric")
