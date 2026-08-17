"""Rectangular-grid and array-orientation contracts."""

import numpy as np
import pytest

from mepgl.builder import StringBuilder
from mepgl.launcher import _grid_geometry, normalize_input_grid


def test_builder_uses_yx_spatial_axis_order() -> None:
    builder = StringBuilder(
        3,
        Nx=7,
        Ny=5,
        x_lim=(-3.0, 3.0),
        y_lim=(-1.0, 1.0),
        multicomponent=True,
    )

    assert builder.x.shape == (5, 7)
    assert builder.y.shape == (5, 7)
    assert np.allclose(builder.x[0], builder.x_ax)
    assert np.allclose(builder.y[:, 0], builder.y_ax)
    assert builder.get_domain_matrices()[0].shape == (5, 7)
    assert builder.generate_matter_fields()[0].shape == (3, 5, 7)
    assert builder.generate_vector_potential()[0].shape == (3, 5, 7)


def test_grid_geometry_supports_distinct_spacings() -> None:
    x_axis = np.linspace(-2.0, 2.0, 9)
    y_axis = np.linspace(-1.0, 1.0, 6)
    x, y = np.meshgrid(x_axis, y_axis, indexing="xy")

    grid = _grid_geometry(x, y)

    assert (grid.Ny, grid.Nx) == x.shape
    assert grid.dx == 0.5
    assert np.isclose(grid.dy, 0.4)
    assert not grid.legacy_orientation


@pytest.mark.parametrize(
    ("Nx", "Ny", "Lx", "Ly"),
    [
        (201, 201, 8.0, 8.0),  # examples/single_component_vortex_entry.py
        (401, 401, 12.0, 12.0),  # examples/two_component_vortex_entry.py
        (400, 400, 8.0, 8.0),  # the paper-scale mesh suggested by the README
        (1100, 13, 4.0, 3.0),  # a fine axis beside a coarse one
    ],
)
def test_grid_geometry_accepts_single_precision_meshes(Nx, Ny, Lx, Ly) -> None:
    """Uniform meshes stay uniform after being stored at solver precision.

    A single-precision coordinate carries a representation error proportional to
    its own magnitude, which dwarfs the spacing on a fine mesh. A uniformity
    tolerance tied to the spacing rejected these example-scale meshes.
    """
    x, y = np.meshgrid(
        np.linspace(-Lx / 2, Lx / 2, Nx).astype(np.float32),
        np.linspace(-Ly / 2, Ly / 2, Ny).astype(np.float32),
        indexing="xy",
    )

    grid = _grid_geometry(x, y)

    assert (grid.Ny, grid.Nx) == (Ny, Nx)
    assert np.isclose(grid.dx, Lx / (Nx - 1))
    assert np.isclose(grid.dy, Ly / (Ny - 1))


@pytest.mark.parametrize("axis", ["x", "y"])
def test_grid_geometry_rejects_non_uniform_mesh(axis) -> None:
    """The looser tolerance must still reject a genuinely non-uniform mesh."""
    uniform = np.linspace(-4.0, 4.0, 201).astype(np.float32)
    displaced = uniform.copy()
    displaced[100] += np.float32(0.02)
    x_axis, y_axis = (displaced, uniform) if axis == "x" else (uniform, displaced)
    x, y = np.meshgrid(x_axis, y_axis, indexing="xy")

    with pytest.raises(ValueError, match="uniformly spaced"):
        _grid_geometry(x, y)


def test_grid_geometry_identifies_legacy_xy_orientation() -> None:
    x, y = np.meshgrid(
        np.linspace(-2.0, 2.0, 9),
        np.linspace(-1.0, 1.0, 6),
        indexing="ij",
    )

    grid = _grid_geometry(x, y)

    assert (grid.Ny, grid.Nx) == (6, 9)
    assert grid.legacy_orientation


def test_input_normalization_transposes_every_legacy_spatial_array(tmp_path) -> None:
    input_dir = tmp_path / "input_data"
    frame_dir = input_dir / "0"
    frame_dir.mkdir(parents=True)
    x, y = np.meshgrid(
        np.linspace(-2.0, 2.0, 5),
        np.linspace(-1.0, 1.0, 3),
        indexing="ij",
    )
    values = np.arange(15).reshape(5, 3)
    np.save(input_dir / "x.npy", x)
    np.save(input_dir / "y.npy", y)
    for name in (
        "comp_domain",
        "sc_domain",
        "a_1",
        "b_1",
        "m_xx_1",
        "m_yy_1",
        "a_2",
        "b_2",
        "m_xx_2",
        "m_yy_2",
        "h",
    ):
        np.save(input_dir / f"{name}.npy", values)
    for name in ("ax", "ay", "u_1", "v_1", "u_2", "v_2"):
        np.save(frame_dir / f"{name}.npy", values)

    grid = normalize_input_grid(input_dir, multicomponent=True)

    assert (grid.Ny, grid.Nx) == (3, 5)
    np.testing.assert_array_equal(np.load(input_dir / "a_1.npy"), values.T)
    np.testing.assert_array_equal(np.load(frame_dir / "u_2.npy"), values.T)
