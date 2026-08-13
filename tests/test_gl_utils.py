"""Tests for Ginzburg-Landau path diagnostics."""

import numpy as np

from mepgl.gl_utils import compute_winding


def test_compute_winding_uses_wrapped_boundary_phase() -> None:
    axis = np.linspace(-1.0, 1.0, 41)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    no_vortex = np.ones_like(x, dtype=complex)
    negative_vortex = np.exp(-1j * np.arctan2(y, x))

    field = np.stack((no_vortex, negative_vortex))
    winding = compute_winding(field.real, field.imag)

    np.testing.assert_array_equal(winding, [0.0, -1.0])
