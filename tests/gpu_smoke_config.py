"""Small deterministic configuration used by ``pixi run gpu-check``."""

import numpy as np

from mepgl_lib.builder import StringBuilder

simulation_name = "mepgl_smoke"
dev_number = 0
double_precision = False

F = np.array([3])
iterations = np.array([1])
modes = np.array(["S"])
default_relaxation_step_number = 1

multicomponent = True
thin_film = False

N = 17
L = 4.0
x_lim = (-L / 2, L / 2)
y_lim = (-L / 2, L / 2)

builder = StringBuilder(
    F[0], Nx=N, Ny=N, x_lim=x_lim, y_lim=y_lim, multicomponent=multicomponent
)
x, y = builder.x, builder.y
dx = builder.x_ax[1] - builder.x_ax[0]
comp_domain, sc_domain = builder.get_domain_matrices()

ones = np.ones((N, N), dtype=float)
a_1 = -ones.copy()
b_1 = ones.copy()
m_xx_1 = ones.copy()
m_yy_1 = ones.copy()
a_2 = -ones.copy()
b_2 = ones.copy()
m_xx_2 = ones.copy()
m_yy_2 = ones.copy()

q_1 = -1.0
q_2 = -1.0
eta = 0.0
gamma = 0.0
delta = 0.0
h = np.zeros((N, N), dtype=float)

np.random.seed(0)
u_1, v_1, u_2, v_2 = builder.generate_matter_fields(noise=0.01)
ax, ay = builder.generate_vector_potential()
