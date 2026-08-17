"""Tests for simulation summary-plot layout and scaling."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.quiver import Quiver

from mepgl.plot_utils import (
    plot_path_parameterization,
    plot_path_summary,
    plot_single_component_frame,
    plot_two_component_frame,
    pseudospin_plot,
)


def _sample_fields(frames: int = 3):
    axis = np.linspace(-2.0, 2.0, 9)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    radius = np.hypot(x, y)
    amplitudes = np.stack([1.0 - 0.2 * np.exp(-radius**2) for _ in range(frames)])
    magnetic_field = np.stack(
        [(frame + 1) * 0.01 * np.cos(x) * np.cos(y) for frame in range(frames)]
    )
    phase = np.stack([np.arctan2(y, x) for _ in range(frames)])
    energy = np.array([1.0, 1.2, 1.05])
    path = np.linspace(0.0, 1.0, frames)
    return x, y, amplitudes, magnetic_field, phase, energy, path


def test_single_component_panels_are_aligned_and_separate() -> None:
    x, y, amplitudes, magnetic_field, _, energy, path = _sample_fields()

    figure = plot_single_component_frame(
        1, x, y, energy, path, amplitudes, magnetic_field
    )
    figure.canvas.draw()
    axes = {axis.get_title(): axis for axis in figure.axes}

    assert {r"$|\psi|$", r"$B_z$", "Minimum-energy path"} <= axes.keys()
    assert axes[r"$|\psi|$"].get_position().width == pytest.approx(
        axes[r"$B_z$"].get_position().width, rel=0.02
    )
    assert axes[r"$B_z$"].get_position().x1 < axes["Minimum-energy path"].get_position().x0
    plt.close(figure)


def test_two_component_energy_panel_spans_both_field_rows() -> None:
    x, y, amplitudes, magnetic_field, phase, energy, path = _sample_fields()

    figure = plot_two_component_frame(
        1,
        x,
        y,
        energy,
        path,
        amplitudes,
        0.8 * amplitudes,
        phase,
        magnetic_field,
    )
    figure.canvas.draw()
    axes = {axis.get_title(): axis for axis in figure.axes}
    field_axes = [
        axes[r"$|\psi_1|$"],
        axes[r"$|\psi_2|$"],
        axes[r"$\Delta\theta_{12}$"],
        axes[r"$B_z$"],
    ]
    energy_axis = axes["Minimum-energy path"]

    assert max(axis.get_position().x1 for axis in field_axes) < energy_axis.get_position().x0
    assert energy_axis.get_position().height > 1.8 * field_axes[0].get_position().height
    plt.close(figure)


def test_two_component_relative_phase_is_wrapped() -> None:
    x, y, amplitudes, magnetic_field, phase, energy, path = _sample_fields()
    phase[1] += 2 * np.pi

    figure = plot_two_component_frame(
        1,
        x,
        y,
        energy,
        path,
        amplitudes,
        0.8 * amplitudes,
        phase,
        magnetic_field,
    )
    phase_axis = next(axis for axis in figure.axes if axis.get_title() == r"$\Delta\theta_{12}$")
    plotted_values = np.concatenate(
        [collection.get_array() for collection in phase_axis.collections]
    )

    assert np.nanmin(plotted_values) >= -np.pi
    assert np.nanmax(plotted_values) <= np.pi
    plt.close(figure)


def test_constant_arc_length_uses_normalized_frame_index() -> None:
    x, y, amplitudes, magnetic_field, _, energy, path = _sample_fields()

    figure = plot_single_component_frame(
        1, x, y, energy, np.zeros_like(path), amplitudes, magnetic_field
    )
    energy_axis = next(
        axis for axis in figure.axes if axis.get_title() == "Minimum-energy path"
    )

    assert energy_axis.get_xlabel() == "Normalized frame index"
    assert energy_axis.lines[0].get_xdata() == pytest.approx([0.0, 0.5, 1.0])
    plt.close(figure)


def test_pseudospin_plot_uses_full_domain_and_normalized_transverse_spin() -> None:
    axis = np.linspace(-3.0, 4.0, 9)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    amplitude = np.ones_like(x)

    figure, axis = pseudospin_plot(x, y, amplitude, amplitude, np.zeros_like(x))
    quiver = next(collection for collection in axis.collections if isinstance(collection, Quiver))

    assert axis.get_xlim() == pytest.approx((-3.0, 4.0))
    assert axis.get_ylim() == pytest.approx((-3.0, 4.0))
    assert quiver.U == pytest.approx(np.ones_like(quiver.U))
    plt.close(figure)


def test_path_summary_combines_energy_winding_and_normalized_flux() -> None:
    path = np.linspace(0.0, 1.0, 5)
    energy = np.array([2.0, 2.2, 2.4, 2.1, 1.9])
    winding = np.array([0.0, 0.0, -1.0, -1.0, -1.0])
    flux_quanta = np.linspace(2.5, 3.5, 5)

    figure, axes = plot_path_summary(path, energy, [winding], flux_quanta)

    assert len(axes) == 3
    assert axes[0].get_ylabel() == r"$F-F(0)$"
    assert axes[0].lines[0].get_ydata() == pytest.approx([0.0, 0.2, 0.4, 0.1, -0.1])
    assert axes[1].get_ylabel() == "Winding"
    assert axes[2].get_ylabel() == r"$\Phi/\Phi_0$"
    plt.close(figure)


def test_path_parameterization_compares_both_coordinates() -> None:
    geometric = np.array([0.0, 0.1, 0.5, 0.8, 1.0])
    physical = np.array([0.0, 0.3, 0.6, 0.9, 1.0])

    figure, axis = plot_path_parameterization(geometric, physical)

    assert len(axis.lines) == 2
    assert [line.get_label() for line in axis.lines] == [
        r"Geometric $s$",
        r"Physical $s$",
    ]
    assert axis.get_xlabel() == "Normalized frame index"
    plt.close(figure)
