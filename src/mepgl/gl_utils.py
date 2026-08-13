"""
Various function to manipulate GL strings.
"""

import numpy as np


def compute_winding(u, v):
    """Return the integer phase winding around each frame boundary."""

    phase = np.angle(np.asarray(u) + 1j * np.asarray(v))
    boundary = np.concatenate(
        (
            phase[:, :, 0],
            phase[:, -1, 1:],
            phase[:, -2::-1, -1],
            phase[:, 0, -2:0:-1],
        ),
        axis=1,
    )
    phase_steps = np.angle(
        np.exp(1j * (np.roll(boundary, -1, axis=1) - boundary))
    )
    return np.rint(np.sum(phase_steps, axis=1) / (2 * np.pi))
