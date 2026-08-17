#!/usr/bin/env python3
import numpy as np

from mepgl.builder import StringBuilder

# GPU number and precision
dev_number = 0
double_precision = False

# Single-component path with two independent vortices entering from opposite
# edges, illustrating `StringBuilder.add_vortex` called more than once for
# the same component. The final frame holds a two-vortex state instead of
# the single-vortex endpoint used by single_component_vortex_entry.py.
simulation_name = "two_vortex_entry"

F = np.array([41])
max_iterations = np.array([200])
modes = np.array(["L"])

# Deliberately no `convergence` mapping. Two vortices entering from opposite
# edges pass through a metastable configuration: the barrier holds near 2.98 from
# roughly iteration 20 to 120, then breaks through to 2.50 by 150 and 2.16 by
# 200. A residual-based criterion reads that plateau as converged and stops about
# 38% high, so this path has to be driven by the iteration count. The barrier is
# still descending at 200; raise this limit before quoting a value.

default_relaxation_step_number = 20

multicomponent = False
thin_film = False

########################################################################

N = 201
L = 10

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

# Vortex A enters from the right edge and settles at x = +3.
xv_a = np.linspace(L / 2 + 4.0, 3.0, F[0])
yv_a = np.zeros(F[0])
winding_a = -np.ones(F[0])

# Vortex B enters from the left edge and settles at x = -3.
xv_b = np.linspace(-(L / 2 + 4.0), -3.0, F[0])
yv_b = np.zeros(F[0])
winding_b = -np.ones(F[0])

builder.add_vortex(xv_a, yv_a, winding_a, component=1)
builder.add_vortex(xv_b, yv_b, winding_b, component=1)

u_1, v_1, u_2, v_2 = builder.generate_matter_fields(
    psi_abs_1=psi0_1, psi_abs_2=psi0_2, noise=0.0
)

builder.B_z = h_z
ax, ay = builder.generate_vector_potential(gauge="symmetric")
