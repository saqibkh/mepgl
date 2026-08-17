"""Small deterministic configuration used by ``pixi run gpu-check``."""

import numpy as np

from mepgl.builder import StringBuilder

simulation_name = "mepgl_smoke"
dev_number = 0
double_precision = False

F = np.array([3])
iterations = np.array([1])
modes = np.array(["S"])
default_relaxation_step_number = 1

multicomponent = True
thin_film = False

Nx = 19
Ny = 13
x_lim = (-2.0, 2.0)
y_lim = (-1.5, 1.5)

builder = StringBuilder(
    F[0], Nx=Nx, Ny=Ny, x_lim=x_lim, y_lim=y_lim, multicomponent=multicomponent
)
x, y = builder.x, builder.y
comp_domain, sc_domain = builder.get_domain_matrices()

ones = np.ones((Ny, Nx), dtype=float)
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
h = np.zeros((Ny, Nx), dtype=float)

np.random.seed(0)
u_1, v_1, u_2, v_2 = builder.generate_matter_fields(noise=0.01)
ax, ay = builder.generate_vector_potential()
