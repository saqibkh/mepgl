#!/usr/bin/env python3
import numpy as np

from mepgl.builder import StringBuilder

# GPU number and precision
dev_number = 0
double_precision = False

# Reduced-size reproduction of the straight-edge vortex-entry path in Fig. 1
# of Benfenati et al., Phys. Rev. B 101, 220505 (2020).
simulation_name = "single_component_vortex_entry"

# The string connects a vortex-free state to a state with one vortex at the
# sample center. Intermediate frames move the vortex through the right edge.
F = np.array([41])

# Maximum number of iterations per stage
max_iterations = np.array([200])

# Stopping criteria calibrated to the string method's reparameterization limit
# cycle. Every outer iteration redistributes the frames, so the RMS path
# displacement settles at a nonzero floor (~1.5e-2 of the path scale for this
# family of runs) rather than decaying, and the barrier rings at ~1e-3 of its
# value. Tolerances below those floors can never be met, in single or double
# precision, at any frame count. `min_iterations` prevents the erratic barrier
# residual from stopping the run while the barrier is still drifting, and
# `patience` rides out the ringing.
convergence = {
    "barrier_rtol": 2e-3,
    "barrier_atol": 1e-6,
    "path_rtol": 3e-2,
    "path_atol": 1e-6,
    "min_iterations": 25,
    "patience": 5,
}

# Modes of each stage:
# M -> Maxwell solver
# S -> Normal solver
# L -> SSM with linear spline
# C -> SSM with cubic spline
modes = np.array(["L"])

default_relaxation_step_number = 20

multicomponent = False
thin_film = False

########################################################################

# The paper used at least 80 frames on a 400 x 400 mesh. This reduced first
# pass preserves its dimensionless material and field parameters; increase N
# and F before using the energy barrier quantitatively.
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

# Translate the paper's convention into the solver convention term by term:
#
# paper:  (1/2) |(-i (2/kappa) grad + A) psi|^2
# solver: (1/2m) |(-i grad - q A) psi|^2
#
# Therefore m = kappa^2/4 and q = -kappa/2. The remaining choices a=-1 and
# b=1 reproduce (1/2)(1-|psi|^2)^2, and h is measured directly in units of H_c.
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

# Figure 1 uses H = 0.6 H_c. At the previous value 0.8 H_c the Meissner
# endpoint could lose metastability and acquire a vortex during relaxation.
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

# Frame 0 is topologically vortex-free because the core lies outside the
# sample. The final frame places one vortex at the center; the string method
# relaxes and redistributes the frames between the two states.
xv = np.linspace(L / 2 + 4.0, 0.0, F[0])
yv = np.zeros(F[0])
winding = -np.ones(F[0])

builder.add_vortex(xv, yv, winding, component=1)

u_1, v_1, u_2, v_2 = builder.generate_matter_fields(
    psi_abs_1=psi0_1, psi_abs_2=psi0_2, noise=0.0
)

builder.B_z = h_z
ax, ay = builder.generate_vector_potential(gauge="symmetric")
