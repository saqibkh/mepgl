"""
Various function to manipulate GL strings.
"""

import numpy as np
from numba import jit


@jit(cache=True)
def compute_winding(u, v):
    """
    Compute the winding number for a field in each frame of a GL string.
    """

    F, N, _ = u.shape
    w = np.zeros(F)

    for n in range(F):

        for i in range(N - 1):
            w[n] += (
                +u[n, i, 0] * (v[n, i + 1, 0] - v[n, i, 0])
                - v[n, i, 0] * (u[n, i + 1, 0] - u[n, i, 0])
            ) / (u[n, i, 0] ** 2 + v[n, i, 0] ** 2)

            w[n] += (
                +u[n, -1, i] * (v[n, -1, i + 1] - v[n, -1, i])
                - v[n, -1, i] * (u[n, -1, i + 1] - u[n, -1, i])
            ) / (u[n, -1, i] ** 2 + v[n, -1, i] ** 2)

            w[n] += (
                +u[n, -1 - i, -1] * (v[n, -2 - i, -1] - v[n, -1 - i, -1])
                - v[n, -1 - i, -1] * (u[n, -2 - i, -1] - u[n, -1 - i, -1])
            ) / (u[n, -1 - i, -1] ** 2 + v[n, -1 - i, -1] ** 2)

            w[n] += (
                +u[n, 0, -1 - i] * (v[n, 0, -2 - i] - v[n, 0, -1 - i])
                - v[n, 0, -1 - i] * (u[n, 0, -2 - i] - u[n, 0, -1 - i])
            ) / (u[n, 0, -1 - i] ** 2 + v[n, 0, -1 - i] ** 2)

    return w
