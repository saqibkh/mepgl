from importlib.resources import files

import numpy as np
from matplotlib import animation, cm, colorbar, colors, gridspec
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.mplot3d import Axes3D
from scipy.ndimage import uniform_filter

plt.style.use(str(files("mepgl").joinpath("mepgl.mplstyle")))

############################### STATIC PLOTS SINGLE COMPONENT ###############################


def mfep_with_bl(x, y, s_ph, fenergy, psi_abs, b, j_x, j_y, bl, x_ax, x0):

    ns = fenergy.argmax()
    j = np.sqrt(j_x ** 2 + j_y ** 2)
    levels_j = np.linspace(0, np.nanmax(j), 64)

    nx, ny = x.shape
    dn = max(1, int(nx * 4 / 100))
    delta = max(1, int((nx - 2 * dn) / 5))

    X = x[dn:-dn:delta, dn:-dn:delta]
    Y = y[dn:-dn:delta, dn:-dn:delta]

    a_color = [232 / 255, 211 / 255, 63 / 255, 1]
    a_width = 0.015

    fig = plt.figure(figsize=(4, 3))
    gs = gridspec.GridSpec(
        4,
        4,
        wspace=0.08,
        width_ratios=[1, 1, 1, 0.08],
        height_ratios=[0.005, 2, 2, 0.5],
    )

    ax = plt.subplot(gs[0:2, 0])
    ax.contourf(x, y, j[0], levels=levels_j, cmap="Blues_r")
    ax.set_yticks([-4.5, 0, 4.5])
    ax.set_xticks([-4.5, 0, 4.5])
    ax.set_yticklabels(["-5", "0", "5"])
    ax.set_xticklabels(["-5", "0", "5"])
    ax.set_aspect("equal")

    U = uniform_filter(j_x[0], delta)[dn:-dn:delta, dn:-dn:delta]
    V = uniform_filter(j_y[0], delta)[dn:-dn:delta, dn:-dn:delta]

    U[np.abs(U) < 1e-8] = 0
    V[np.abs(V) < 1e-8] = 0

    ax.quiver(
        X,
        Y,
        U,
        V,
        color=a_color,
        scale=9 * np.max(np.sqrt(U ** 2 + V ** 2)),
        width=a_width,
    )

    ax = plt.subplot(gs[0:2, 1])
    ax.contourf(x, y, j[ns], levels=levels_j, cmap="Blues_r")
    ax.set_yticks([-4.5, 0, 4.5])
    ax.set_xticks([-4.5, 0, 4.5])
    ax.set_yticklabels([])
    ax.set_xticklabels(["-5", "0", "5"])
    ax.set_aspect("equal")

    U = uniform_filter(j_x[ns], delta)[dn:-dn:delta, dn:-dn:delta]
    V = uniform_filter(j_y[ns], delta)[dn:-dn:delta, dn:-dn:delta]

    U[np.abs(U) < 1e-8] = 0
    V[np.abs(V) < 1e-8] = 0

    ax.quiver(
        X,
        Y,
        U,
        V,
        color=a_color,
        scale=9 * np.max(np.sqrt(U ** 2 + V ** 2)),
        width=a_width,
    )

    ax = plt.subplot(gs[0:2, 2])
    im = ax.contourf(x, y, j[-1], levels=levels_j, cmap="Blues_r")
    ax.set_yticks([-4.5, 0, 4.5])
    ax.set_xticks([-4.5, 0, 4.5])
    ax.set_yticklabels([])
    ax.set_xticklabels(["-5", "0", "5"])
    ax.set_aspect("equal")

    U = uniform_filter(j_x[-1], delta)[dn:-dn:delta, dn:-dn:delta]
    V = uniform_filter(j_y[-1], delta)[dn:-dn:delta, dn:-dn:delta]

    U[np.abs(U) < 1e-8] = 0
    V[np.abs(V) < 1e-8] = 0

    ax.quiver(
        X,
        Y,
        U,
        V,
        color=a_color,
        scale=9 * np.max(np.sqrt(U ** 2 + V ** 2)),
        width=a_width,
    )

    cax = plt.subplot(gs[1, 3])

    fig.colorbar(im, cax=cax, format="%1.1f", ticks=np.linspace(j.min(), j.max(), 3))
    # cbar = fig.colorbar(im, cax=cax, format="%1.1f", ticks=np.linspace(psi_abs.min(), psi_abs.max(), 3))
    # cbar.set_label(r"$|\psi|$") #, rotation=0)
    cax.set_title(r"$\left| \mathbf{j} \right|$", size=13)

    ax = plt.subplot(gs[2:, :])
    # ax.plot(s_ph, fenergy, color="C7", linewidth=0.8)
    ax.plot(x_ax, bl, "--", color="C7", linewidth=0.8, label="BL model")
    ax.plot(
        np.abs(x0 - x[-1, -1]),
        fenergy,
        ".",
        color="r",
        markersize=2,
        alpha=0.9,
        label="MFEP",
    )
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$F(x)$")
    ax.legend()

    gs.tight_layout(fig, pad=0.2)
    return fig


def mfep_psi_B(x, y, fenergy, psi_abs, b, j_x, j_y):

    ns = fenergy.argmax()

    levels = np.linspace(0, np.nanmax(psi_abs), 20)

    fig, ax = plt.subplots(2, 3, dpi=300, figsize=(7, 3), sharex=True, sharey=True)

    ax[0, 0].contourf(x, y, psi_abs[0], levels=levels, cmap="viridis_r")
    ax[0, 1].contourf(x, y, psi_abs[ns], levels=levels, cmap="viridis_r")
    im = ax[0, 2].contourf(x, y, psi_abs[-1], levels=levels, cmap="viridis_r")

    divider = make_axes_locatable(ax[0, 2])
    cax = divider.append_axes("right", size="5%", pad=0.1)

    cbar = fig.colorbar(im, cax=cax, format="%1.1f", ticks=np.linspace(0, 1, 3))
    cbar.set_label(r"$|\psi|$")

    nx, ny = x.shape
    delta = max(1, int(nx / 25))

    X = x[::delta, ::delta]
    Y = y[::delta, ::delta]

    U = uniform_filter(j_x[0], delta)[::delta, ::delta]
    V = uniform_filter(j_y[0], delta)[::delta, ::delta]

    U[np.abs(U) < 1e-8] = 0
    V[np.abs(V) < 1e-8] = 0

    ax[0, 0].quiver(
        X,
        Y,
        U,
        V,
        color=[0.9, 0.9, 0.9, 0.4],
        scale=18 * np.max(np.sqrt(U ** 2 + V ** 2)),
    )

    U = uniform_filter(j_x[ns], delta)[::delta, ::delta]
    V = uniform_filter(j_y[ns], delta)[::delta, ::delta]

    U[np.abs(U) < 1e-8] = 0
    V[np.abs(V) < 1e-8] = 0

    ax[0, 1].quiver(
        X,
        Y,
        U,
        V,
        color=[0.9, 0.9, 0.9, 0.4],
        scale=18 * np.max(np.sqrt(U ** 2 + V ** 2)),
    )

    U = uniform_filter(j_x[-1], delta)[::delta, ::delta]
    V = uniform_filter(j_y[-1], delta)[::delta, ::delta]

    U[np.abs(U) < 1e-8] = 0
    V[np.abs(V) < 1e-8] = 0

    ax[0, 2].quiver(
        X,
        Y,
        U,
        V,
        color=[0.9, 0.9, 0.9, 0.4],
        scale=18 * np.max(np.sqrt(U ** 2 + V ** 2)),
    )

    levels = np.linspace(np.nanmin(b), np.nanmax(b), 40)

    ax[1, 0].contourf(x, y, b[0], levels=levels, cmap="jet")
    ax[1, 1].contourf(x, y, b[ns], levels=levels, cmap="jet")
    im = ax[1, 2].contourf(x, y, b[-1], levels=levels, cmap="jet")

    divider = make_axes_locatable(ax[1, 2])
    cax = divider.append_axes("right", size="5%", pad=0.1)

    cbar = fig.colorbar(
        im, cax=cax, format="%1.1f", ticks=np.linspace(np.nanmin(b), np.nanmax(b), 3)
    )
    cbar.set_label(r"$|\vec B|$")

    fig.tight_layout(pad=1.0, w_pad=1.0, h_pad=1.0)

    return fig, ax


def plot_single(x, y, fenergy, psi_abs, b, j_x, j_y):

    # levels = np.linspace(0, 1, 20)
    levels = np.linspace(0, np.nanmax(psi_abs), 20)

    fig, ax = plt.subplots(1, 3, dpi=300, figsize=(16, 4), sharex=True, sharey=True)

    im = ax[0].contourf(x, y, psi_abs[0], levels=levels, cmap="viridis_r")

    divider = make_axes_locatable(ax[0])
    cax = divider.append_axes("right", size="5%", pad=0.1)

    cbar = fig.colorbar(im, cax=cax, format="%1.1f", ticks=np.linspace(0, 1, 3))

    # levels = np.linspace(0, b.max(), 40)
    levels = np.linspace(np.nanmin(b), np.nanmax(b), 40)

    im = ax[1].contourf(x, y, b[0], levels=levels, cmap="jet")

    divider = make_axes_locatable(ax[1])
    cax = divider.append_axes("right", size="5%", pad=0.1)

    # cbar = fig.colorbar(im, cax=cax, format="%1.1f", ticks=np.linspace(0,b.max(),3))
    cbar = fig.colorbar(
        im, cax=cax, format="%1.1f", ticks=np.linspace(np.nanmin(b), np.nanmax(b), 3)
    )

    nx, ny = x.shape
    delta = max(1, int(nx / 32))

    X = x[::delta, ::delta]
    Y = y[::delta, ::delta]

    U = uniform_filter(j_x[0], delta)[::delta, ::delta]
    V = uniform_filter(j_y[0], delta)[::delta, ::delta]

    U[np.abs(U) < 1e-8] = 0
    V[np.abs(V) < 1e-8] = 0

    ax[2].quiver(X, Y, U, V, scale=110 * np.max(np.sqrt(U ** 2 + V ** 2)))

    ax[0].set_title(r"Order parameter $\psi$")
    ax[1].set_title(r"Magnetic field magnitude $\abs{\vec{B}}$")
    ax[2].set_title(r"Superconductive current $\vec j_s$")

    fig.tight_layout()

    return fig, ax


def current_with_abs(x, y, j_x, j_y, psi_abs, borders=None):
    fig, ax = plt.subplots(dpi=300)

    levels = np.linspace(0, 1, 20)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)

    im = ax.contourf(x, y, psi_abs, levels=levels)

    cbar = fig.colorbar(im, cax=cax, format="%1.1f", ticks=np.linspace(0, 1, 11))
    cbar.set_label(r"$|\psi|$")

    ax.set_xlabel("x")
    ax.set_ylabel("y")

    nx, ny = x.shape

    delta = max(1, int(nx / 32))

    X = x[::delta, ::delta]
    Y = y[::delta, ::delta]

    U = uniform_filter(j_x, delta)[::delta, ::delta]
    V = uniform_filter(j_y, delta)[::delta, ::delta]

    ax.quiver(X, Y, U, V, color=[0.2, 0.2, 0.2, 0.6], scale=6)

    if borders is not None:
        idx_x, idx_y = np.argwhere(borders == 1).T
        xx = x[idx_x, idx_y]
        yy = y[idx_x, idx_y]
        ax.scatter(xx, yy, 0.05, "r")

    fig.tight_layout()

    return fig, ax


def _plot_field(fig, ax, x, y, values, limits, *, cmap, title, ticks=None):
    """Draw one aligned scalar-field panel and its colorbar."""

    lower, upper = limits
    levels = np.linspace(lower, upper, 64)
    image = ax.contourf(x, y, values, levels=levels, cmap=cmap)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    colorbar_ticks = ticks if ticks is not None else np.linspace(lower, upper, 3)
    colorbar = fig.colorbar(
        image, ax=ax, fraction=0.05, pad=0.03, format="%.2g", ticks=colorbar_ticks
    )
    return colorbar


def _data_limits(values, *, lower_bound=None):
    """Return finite plotting limits, expanding constant data when necessary."""

    finite = np.asarray(values)[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("cannot plot an array without finite values")

    lower = float(np.min(finite))
    upper = float(np.max(finite))
    if lower_bound is not None:
        lower = min(lower, lower_bound)
    if np.isclose(lower, upper):
        padding = max(abs(lower) * 0.05, 1e-12)
        lower -= padding
        upper += padding
    return lower, upper


def _plot_energy_path(ax, n, s, fenergy):
    """Plot the path energy and highlight the selected frame."""

    path = np.asarray(s)
    if np.ptp(path) <= np.finfo(float).eps:
        path = np.linspace(0.0, 1.0, len(fenergy))
        xlabel = "Normalized frame index"
    else:
        xlabel = r"$s$"

    ax.plot(path, fenergy, ".-")
    ax.scatter(
        path[n], fenergy[n], facecolor="none", edgecolor="C3", linewidth=1.5, s=45
    )
    s_lower, s_upper = _data_limits(path)
    energy_lower, energy_upper = _data_limits(fenergy)
    s_padding = 0.03 * (s_upper - s_lower)
    energy_padding = 0.05 * (energy_upper - energy_lower)
    ax.set_xlim(s_lower - s_padding, s_upper + s_padding)
    ax.set_ylim(energy_lower - energy_padding, energy_upper + energy_padding)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$F$")
    ax.set_title("Minimum-energy path")


def plot_path_summary(s, fenergy, windings, flux_quanta):
    """Plot energy, component windings, and flux along a physical path."""

    path = np.asarray(s)
    if np.ptp(path) <= np.finfo(float).eps:
        path = np.linspace(0.0, 1.0, len(fenergy))
        xlabel = "Normalized frame index"
    else:
        xlabel = r"Physical path coordinate $s$"

    relative_energy = np.asarray(fenergy) - fenergy[0]
    figure, axes = plt.subplots(
        3, 1, figsize=(5.5, 6.5), sharex=True, constrained_layout=True
    )

    axes[0].plot(path, relative_energy, ".-")
    axes[0].axhline(0.0, color="0.7", linewidth=0.5)
    axes[0].set_ylabel(r"$F-F(0)$")
    axes[0].set_title("Minimum-energy path summary")

    winding_values = [np.asarray(values) for values in windings]
    for component, values in enumerate(winding_values, start=1):
        axes[1].step(path, values, where="mid", label=rf"$N_{component}$")
        axes[1].scatter(path, values, s=8)
    axes[1].set_ylabel("Winding")
    if len(winding_values) > 1:
        axes[1].legend()
    winding_ticks = np.unique(np.concatenate(winding_values))
    axes[1].set_yticks(winding_ticks)

    axes[2].plot(path, flux_quanta, ".-", color="C3")
    axes[2].set_ylabel(r"$\Phi/\Phi_0$")
    axes[2].set_xlabel(xlabel)

    for axis in axes:
        axis.grid(alpha=0.25)
    return figure, axes


def plot_path_parameterization(s_geometric, s_physical):
    """Compare the two normalized coordinates assigned to path frames."""

    frame_coordinate = np.linspace(0.0, 1.0, len(s_geometric))
    figure, axis = plt.subplots(figsize=(5.5, 3.2), constrained_layout=True)
    axis.plot(frame_coordinate, s_geometric, ".-", label=r"Geometric $s$")
    axis.plot(frame_coordinate, s_physical, ".-", label=r"Physical $s$")
    axis.set_xlabel("Normalized frame index")
    axis.set_ylabel("Normalized path coordinate")
    axis.set_title("Path parameterization")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(-0.02, 1.02)
    axis.grid(alpha=0.25)
    axis.legend()
    return figure, axis


def plot_two_component_frame(
    n, x, y, fenergy, s, psi_abs_1, psi_abs_2, psi_theta_12, b
):
    """Plot a frame from a multicomponent minimum-energy path."""

    amplitude_1_limits = _data_limits(psi_abs_1, lower_bound=0.0)
    amplitude_2_limits = _data_limits(psi_abs_2, lower_bound=0.0)
    magnetic_limits = _data_limits(b)
    phase_limits = (-np.pi, np.pi)
    relative_phase = (psi_theta_12 + np.pi) % (2 * np.pi) - np.pi

    fig = plt.figure(figsize=(9, 5.5), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, width_ratios=(1, 1, 1.35))
    amplitude_1_ax = fig.add_subplot(grid[0, 0])
    amplitude_2_ax = fig.add_subplot(
        grid[0, 1], sharex=amplitude_1_ax, sharey=amplitude_1_ax
    )
    phase_ax = fig.add_subplot(grid[1, 0], sharex=amplitude_1_ax, sharey=amplitude_1_ax)
    magnetic_ax = fig.add_subplot(
        grid[1, 1], sharex=amplitude_1_ax, sharey=amplitude_1_ax
    )
    energy_ax = fig.add_subplot(grid[:, 2])

    _plot_field(
        fig,
        amplitude_1_ax,
        x,
        y,
        psi_abs_1[n],
        amplitude_1_limits,
        cmap="viridis_r",
        title=r"$|\psi_1|$",
    )
    _plot_field(
        fig,
        amplitude_2_ax,
        x,
        y,
        psi_abs_2[n],
        amplitude_2_limits,
        cmap="viridis_r",
        title=r"$|\psi_2|$",
    )
    phase_colorbar = _plot_field(
        fig,
        phase_ax,
        x,
        y,
        relative_phase[n],
        phase_limits,
        cmap="twilight_shifted",
        title=r"$\Delta\theta_{12}$",
        ticks=(-np.pi, 0.0, np.pi),
    )
    phase_colorbar.ax.set_yticklabels((r"$-\pi$", "0", r"$\pi$"))
    _plot_field(
        fig,
        magnetic_ax,
        x,
        y,
        b[n],
        magnetic_limits,
        cmap="coolwarm",
        title=r"$B_z$",
    )
    _plot_energy_path(energy_ax, n, s, fenergy)

    amplitude_1_ax.tick_params(labelbottom=False)
    amplitude_2_ax.tick_params(labelbottom=False, labelleft=False)
    magnetic_ax.tick_params(labelleft=False)
    phase_ax.set_xlabel(r"$x$")
    magnetic_ax.set_xlabel(r"$x$")
    amplitude_1_ax.set_ylabel(r"$y$")
    phase_ax.set_ylabel(r"$y$")
    return fig


def plot_single_component_frame(n, x, y, fenergy, s, psi_abs_1, b):
    """Plot a frame from a single-component minimum-energy path."""

    amplitude_limits = _data_limits(psi_abs_1, lower_bound=0.0)
    magnetic_limits = _data_limits(b)

    fig = plt.figure(figsize=(9, 3.5), constrained_layout=True)
    grid = fig.add_gridspec(1, 3, width_ratios=(1, 1, 1.35))
    amplitude_ax = fig.add_subplot(grid[0, 0])
    magnetic_ax = fig.add_subplot(grid[0, 1], sharex=amplitude_ax, sharey=amplitude_ax)
    energy_ax = fig.add_subplot(grid[0, 2])

    _plot_field(
        fig,
        amplitude_ax,
        x,
        y,
        psi_abs_1[n],
        amplitude_limits,
        cmap="viridis_r",
        title=r"$|\psi|$",
    )
    _plot_field(
        fig,
        magnetic_ax,
        x,
        y,
        b[n],
        magnetic_limits,
        cmap="coolwarm",
        title=r"$B_z$",
    )
    _plot_energy_path(energy_ax, n, s, fenergy)

    amplitude_ax.set_xlabel(r"$x$")
    amplitude_ax.set_ylabel(r"$y$")
    magnetic_ax.set_xlabel(r"$x$")
    magnetic_ax.tick_params(labelleft=False)
    return fig


def complex_plot(x, y, psi_abs, psi_theta):

    N = psi_abs.shape[0]
    M = psi_abs.shape[1]
    hsb = np.zeros((N, M, 3))

    hsb[:, :, 0] = (psi_theta.T / 3.14 + 1) / 2.0
    hsb[:, :, 1] = (1.03 ** 6 - psi_abs.T ** 6) ** (1.0 / 6.0)
    hsb[:, :, 2] = psi_abs.T

    rgb = colors.hsv_to_rgb(hsb.clip(0, 1))

    rgba = np.ones((N, M, 4))
    rgba[:, :, 0:3] = rgb
    nan_mask = np.nan_to_num(psi_abs.T * 0 + 1)
    rgba[:, :, 3] = nan_mask

    fig, ax = plt.subplots(dpi=300)
    ax.imshow(
        rgba,
        origin="lower",
        interpolation="nearest",
        extent=[x.min(), x.max(), y.min(), y.max()],
    )

    fig.tight_layout()

    return fig, ax


def complex_plot_3D(xx, yy, psi_abs, psi_theta):
    fig = plt.figure(dpi=300)
    ax: Axes3D = fig.add_subplot(111, projection="3d")
    theta_deg = (psi_theta / np.pi + 1) / 2
    # cmap = phase(theta_deg)
    cmap = cm.hsv(theta_deg)
    ax.plot_surface(xx, yy, psi_abs, facecolors=cmap)
    ax.set_zlim([0, 2])
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return fig, ax


def vector_potential_plot(x, y, ax, ay, a_max, a_min, title=""):
    fig, axes = plt.subplots(
        nrows=1, ncols=2, sharex=True, sharey=False, dpi=300, figsize=(11, 7)
    )

    fig.suptitle(title, fontsize="x-large")

    im = axes.flat[0].set_title(r"$A_x$")
    im = axes.flat[1].set_title(r"$A_y$")

    im = axes.flat[0].set_aspect("equal")
    im = axes.flat[1].set_aspect("equal")

    levels = np.linspace(a_min, a_max, 32)
    im = axes.flat[0].contourf(x, y, ax, levels=levels)
    im = axes.flat[1].contourf(x, y, ay, levels=levels)

    cax, kw = colorbar.make_axes([ax for ax in axes.flat], orientation="horizontal")
    plt.colorbar(im, cax=cax, **kw)

    fig.tight_layout()

    return fig, ax


def magnetic_field_plot(x, y, b, b_max, b_min):

    levels = np.linspace(b_min, b_max, 40)

    fig, ax = plt.subplots(dpi=300)

    im = ax.contourf(x, y, b, levels=levels, cmap="jet")
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)

    ax.set_xlim([x.min(), x.max()])
    ax.set_ylim([y.min(), y.max()])
    ax.set_aspect("equal")

    ax.set_xlabel("x")
    ax.set_ylabel("y", rotation=0)

    fig.colorbar(im, cax=cax, format="%1.2f")
    fig.tight_layout()

    return fig, ax


def magnetic_field_plot_3D(x, y, b, b_max, b_min):
    fig = plt.figure(dpi=300)

    _x = x[:-1, :-1]
    _y = y[:-1, :-1]
    _b = b[:-1, :-1]

    ax: Axes3D = fig.add_subplot(111, projection="3d")
    ax.plot_surface(_x, _y, _b)
    ax.set_zlim([b_min, b_max])
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    return fig, ax


def current_plot(x, y, j_x, j_y, scale=None, borders=None):

    nx, ny = x.shape

    delta = max(1, int(nx / 50))

    X = x[::delta, ::delta]
    Y = y[::delta, ::delta]

    U = uniform_filter(j_x, delta)[::delta, ::delta]
    V = uniform_filter(j_y, delta)[::delta, ::delta]

    fig, ax = plt.subplots(dpi=300)
    if scale:
        ax.quiver(X, Y, U, V, scale=scale)
    else:
        ax.quiver(X, Y, U, V)

    if borders is not None:
        idx_x, idx_y = np.argwhere(borders == 1).T
        xx = x[idx_x, idx_y]
        yy = y[idx_x, idx_y]
        ax.scatter(xx, yy, 0.05, "r")

    fig.tight_layout()

    return fig, ax


################################## STATIC PLOT MULTICOMPONENT ##################################


def pseudospin_plot(x, y, psi_abs_1, psi_abs_2, theta_12):
    """
    Plot the pseudospin for a multicomponent simulation.
    """

    density = psi_abs_1**2 + psi_abs_2**2
    valid = density > np.finfo(float).eps
    transverse = np.divide(
        2 * psi_abs_1 * psi_abs_2,
        density,
        out=np.full_like(density, np.nan, dtype=float),
        where=valid,
    )
    Sx = transverse * np.cos(theta_12)
    Sy = transverse * np.sin(theta_12)
    Sz = np.divide(
        psi_abs_1**2 - psi_abs_2**2,
        density,
        out=np.full_like(density, np.nan, dtype=float),
        where=valid,
    )

    fig, ax = plt.subplots()

    delta = max(1, int(np.ceil(max(x.shape) / 24)))

    X = uniform_filter(x, delta)[::delta, ::delta]
    Y = uniform_filter(y, delta)[::delta, ::delta]
    U = uniform_filter(Sx, delta)[::delta, ::delta]
    V = uniform_filter(Sy, delta)[::delta, ::delta]
    W = uniform_filter(Sz, delta)[::delta, ::delta]

    norm = colors.Normalize(vmin=-1.0, vmax=1.0)

    im = ax.quiver(X, Y, U, V, W, scale=10, pivot="mid", cmap="coolwarm", norm=norm)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    cbar = fig.colorbar(
        im, cax=cax, format="%1.1f", ticks=np.linspace(-1, 1, 3), label=r"$S_z$"
    )

    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")

    ax.set_xlim(float(np.nanmin(x)), float(np.nanmax(x)))
    ax.set_ylim(float(np.nanmin(y)), float(np.nanmax(y)))
    ax.set_aspect("equal", adjustable="box")

    fig.tight_layout()

    return fig, ax


def pseudospin_plot_3D(x, y, psi_abs_1, psi_abs_2, theta_12):
    """
    Plot the pseudospin for a multicomponent simulation, 3D version.
    """

    n = psi_abs_1 ** 2 + psi_abs_2 ** 2
    Sx = psi_abs_1 * psi_abs_2 / n * np.cos(theta_12)
    Sy = psi_abs_1 * psi_abs_2 / n * np.sin(theta_12)
    Sz = (psi_abs_1 ** 2 - psi_abs_2 ** 2) / n

    fig = plt.figure()
    ax: Axes3D = fig.add_subplot(111, projection="3d")

    nx, ny = x.shape

    delta = max(1, int(nx / 16))

    X = x[nx // 2 :: delta, ny // 4 : -ny // 4 : delta]
    Y = y[nx // 2 :: delta, ny // 4 : -ny // 4 : delta]

    U = uniform_filter(Sx, delta)[nx // 2 :: delta, ny // 4 : -ny // 4 : delta]
    V = uniform_filter(Sy, delta)[nx // 2 :: delta, ny // 4 : -ny // 4 : delta]
    W = uniform_filter(Sz, delta)[nx // 2 :: delta, ny // 4 : -ny // 4 : delta]

    L = np.sqrt(U ** 2 + V ** 2 + W ** 2)

    ax.quiver(X, Y, 0, U, V, W)
    ax.set_zlim([-2, 2])

    fig.tight_layout()

    return fig, ax


####################################### ANIMATIONS #######################################


def current_animation(F, x, y, j_x, j_y, scale, borders=None):

    nx, ny = x.shape

    delta = max(1, int(nx / 50))

    X = x[::delta, ::delta]
    Y = y[::delta, ::delta]

    U = j_x[:, ::delta, ::delta]
    V = j_y[:, ::delta, ::delta]

    fig = plt.figure(dpi=300, figsize=(6, 6))
    ax = plt.axes(xlim=(x.min(), x.max()), ylim=(y.min(), y.max()))
    qv = ax.quiver(X, Y, U[0], V[0])
    ax.set_title("0")

    if borders is not None:
        idx_x, idx_y = np.argwhere(borders == 1).T
        xx = x[idx_x, idx_y]
        yy = y[idx_x, idx_y]
        ax.scatter(xx, yy, 0.05, "r")

    def update_quiver(n):

        qv.set_UVC(U[n], V[n])
        ax.set_title(f"{n}")
        return (qv,)

    anim = animation.FuncAnimation(
        fig, update_quiver, frames=F, interval=250, blit=False
    )
    fig.tight_layout()

    return anim


def magnetic_field_animation(F, x, y, b, borders=None):

    fig = plt.figure(dpi=300)
    ax = fig.add_subplot(111)

    b_max = b.max()
    b_min = b.min()

    levels = np.linspace(b_min, b_max, 40)

    im = ax.contourf(x, y, b[0], levels=levels, cmap="jet")

    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax.set_xlim([x.min(), x.max()])
    ax.set_ylim([y.min(), y.max()])

    ax.set_title("0")

    plt.colorbar(im)

    if borders is not None:
        idx_x, idx_y = np.argwhere(borders == 1).T
        xx = x[idx_x, idx_y]
        yy = y[idx_x, idx_y]
        ax.scatter(xx, yy, 0.05, "k")

    def update_contourf(n):

        ax.contourf(x, y, b[n], levels=levels, cmap="jet")
        ax.set_title(f"{n}")

        return (im,)

    anim = animation.FuncAnimation(
        fig, update_contourf, frames=F, interval=250, blit=False
    )
    fig.tight_layout()

    return anim


def complex_field_animation(F, x, y, psi_abs, psi_theta, borders=None):

    N = psi_abs.shape[1]
    M = psi_abs.shape[2]
    hsb = np.zeros((F, N, M, 3))

    hsb[:, :, :, 0] = (psi_theta.transpose((0, 2, 1)) / 3.14 + 1) / 2.0
    hsb[:, :, :, 1] = (1.02 ** 6 - psi_abs.transpose((0, 2, 1)) ** 6) ** (1.0 / 6.0)
    hsb[:, :, :, 2] = psi_abs.transpose((0, 2, 1))

    rgb = colors.hsv_to_rgb(hsb.clip(0, 1))

    fig, ax = plt.subplots(dpi=300)
    im = ax.imshow(
        rgb[0],
        origin="lower",
        interpolation="lanczos",
        extent=[x.min(), x.max(), y.min(), y.max()],
    )

    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax.set_xlim([x.min(), x.max()])
    ax.set_ylim([y.min(), y.max()])

    ax.set_title("0")

    if borders is not None:
        idx_x, idx_y = np.argwhere(borders == 1).T
        xx = x[idx_x, idx_y]
        yy = y[idx_x, idx_y]
        ax.scatter(xx, yy, 0.05, "r")

    def update_cplot(n):
        im.set_data(rgb[n])
        ax.set_title(f"{n}")
        fig.canvas.draw()
        return (im,)

    anim = animation.FuncAnimation(
        fig, update_cplot, frames=F, interval=250, blit=False
    )
    fig.tight_layout()

    return anim
