#!/usr/bin/env python3

"""
Post-processing implementation used by the MEPGL command-line interface.
"""

import argparse
import importlib.util
import os

import numpy as np

from .gl_utils import compute_winding

############ SETTINGS #############################

# Multicomponent
mgl_plt = True
pseudospin_plt = True

###################################################


# Parse input
parser = argparse.ArgumentParser(description='Post processing.')
parser.add_argument('-s', '--simulation', help="simulation to process")
parser.add_argument('--plots', action='store_true', help="generate plots")
args = parser.parse_args()

if args.plots:
    try:
        from matplotlib import pyplot as plt
        from tqdm import tqdm

        from .plot_utils import (
            plot_path_parameterization,
            plot_path_summary,
            plot_single_component_frame,
            plot_two_component_frame,
            pseudospin_plot,
        )
    except ModuleNotFoundError as error:
        raise SystemExit(
            "Plotting requires the optional dependencies. Install "
            "MEPGL with 'mepgl[plot]' or add matplotlib, scipy, and tqdm."
        ) from error


# If no input argumets are given use config file present in the root directory
if args.simulation is None:
    import config

# If input argument is given use the selected simulation config file
else:
    spec = importlib.util.spec_from_file_location('config', f'./simulations/{args.simulation}/config.py')
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    
# Manually import all the used variables
simulation_name = config.simulation_name
multicomponent = config.multicomponent

###############################################################################

print("Loading data...", end="")

simulation_dir = "./simulations/"+simulation_name+"/"
output_dir = "./simulations/"+simulation_name+"/output_data/"

# Loading meshgrid and external field
x = np.load(output_dir+"x.npy").astype(np.float64)
y = np.load(output_dir+"y.npy").astype(np.float64)

comp_domain = np.load(output_dir+"comp_domain.npy").astype(np.int32)
sc_domain = np.load(output_dir+"sc_domain.npy").astype(np.int32)

a_1 = np.load(output_dir+"a_1.npy").astype(np.float64)
b_1 = np.load(output_dir+"b_1.npy").astype(np.float64)
m_xx_1 = np.load(output_dir+"m_xx_1.npy").astype(np.float64)
m_yy_1 = np.load(output_dir+"m_yy_1.npy").astype(np.float64)

a_2 = np.load(output_dir+"a_2.npy").astype(np.float64)
b_2 = np.load(output_dir+"b_2.npy").astype(np.float64)
m_xx_2 = np.load(output_dir+"m_xx_2.npy").astype(np.float64)
m_yy_2 = np.load(output_dir+"m_yy_2.npy").astype(np.float64)

q = np.load(output_dir+"q.npy").astype(np.float64)
h = np.load(output_dir+"h.npy").astype(np.float64)

fenergy = np.load(output_dir+"fenergy.npy").astype(np.float64)
s_gd = np.load(output_dir+"s.npy").astype(np.float64)
s_ph = np.load(output_dir+"s_jb.npy").astype(np.float64)

dy = y[1, 0] - y[0, 0]
dx = x[0, 1] - x[0, 0]
Ny, Nx = x.shape
F = s_gd.shape[0]
grid_shape = (Ny, Nx)

# Loading fields and states
u_1 = np.zeros(shape=(F, *grid_shape))
v_1 = np.zeros(shape=(F, *grid_shape))
a_x = np.zeros(shape=(F, *grid_shape))
a_y = np.zeros(shape=(F, *grid_shape))
b = np.zeros(shape=(F, *grid_shape))
j_x_1 = np.zeros(shape=(F, *grid_shape))
j_y_1 = np.zeros(shape=(F, *grid_shape))

u_2 = np.zeros(shape=(F, *grid_shape))
v_2 = np.zeros(shape=(F, *grid_shape))
j_x_2 = np.zeros(shape=(F, *grid_shape))
j_y_2 = np.zeros(shape=(F, *grid_shape))


# Build mask
comp_mask = np.ones(grid_shape)
sc_mask = np.ones(grid_shape)
comp_mask[comp_domain==0] = np.nan
sc_mask[sc_domain==0] = np.nan
    
for n in range(F):
    u_1[n] = np.load(output_dir + f"{n}/u_1.npy").astype(np.float64)
    v_1[n] = np.load(output_dir + f"{n}/v_1.npy").astype(np.float64)
    a_x[n] = np.load(output_dir + f"{n}/ax.npy").astype(np.float64)
    a_y[n] = np.load(output_dir + f"{n}/ay.npy").astype(np.float64)
    b[n] = np.load(output_dir + f"{n}/b.npy").astype(np.float64)
    j_x_1[n] = np.load(output_dir + f"{n}/jx_1.npy").astype(np.float64)
    j_y_1[n] = np.load(output_dir + f"{n}/jy_1.npy").astype(np.float64)
    
    if multicomponent:
        u_2[n] = np.load(output_dir + f"{n}/u_2.npy").astype(np.float64)
        v_2[n] = np.load(output_dir + f"{n}/v_2.npy").astype(np.float64)
        j_x_2[n] = np.load(output_dir + f"{n}/jx_2.npy").astype(np.float64)
        j_y_2[n] = np.load(output_dir + f"{n}/jy_2.npy").astype(np.float64)        

print(" done.")
    

#################### COMPUTING QUANTITIES #####################################
print("Elaborating data...", end="")

# Compute superconducting field
psi_abs_1 = np.sqrt(u_1**2+v_1**2)
psi_theta_1 = np.arctan2(v_1, u_1)
if multicomponent:
    psi_abs_2 = np.sqrt(u_2**2+v_2**2)
    psi_theta_2 = np.arctan2(v_2, u_2)    
    psi_theta_12 = psi_theta_1 - psi_theta_2

phi = np.sum(b, axis=(1, 2)) * dx * dy

# Winding number

w_1 = compute_winding(u_1, v_1)
if multicomponent:
    w_2 = compute_winding(u_2, v_2)
else:
    w_2 = None

if np.isclose(q[0], 0.0):
    raise ValueError("cannot normalize magnetic flux when q_1 is zero")
phi_0 = 2 * np.pi / abs(q[0])
phi_over_phi_0 = phi / phi_0

# Saving data
np.savez(simulation_dir + f"{simulation_name}.npz", fenergy=fenergy,
                                                    s_gd=s_gd,
                                                    s_ph=s_ph,
                                                    w_1 = w_1,
                                                    w_2 = w_2, 
                                                    phi = phi,
                                                    phi_0 = phi_0,
                                                    phi_over_phi_0 = phi_over_phi_0)

print(" done.")
if args.plots:
    ############################ PLOTS  ############################################

    # Make a directory for the plots
    plot_dir = "./simulations/"+simulation_name+"/plots/"
    os.makedirs(plot_dir, exist_ok = True)

    # Remove old output
    #if os.path.exists(plot_dir):
    #    shutil.rmtree(plot_dir)

    ## Plotting stats
    ## iter_axis = np.arange(0, f_opt.shape[1])
    #
    ## fig, ax1 = plt.subplots()
    ## for n in range(F_final):
    ##     ax1.plot(iter_axis, f_opt[n], label=f"{n}")
    ## plt.title('Free Energy')
    ## plt.savefig(plot_dir+"fenergy_iter.pdf")
    #
    ## fig, ax2 = plt.subplots()
    ## ax2.set_yscale('log')
    ## for n in range(F_final):
    ##     ax2.plot(iter_axis, g_norm2[n], ':', label=f"{n}")
    ## plt.title(r"$||g||^2$")
    ## plt.savefig(plot_dir+"g_norm2.pdf")

    winding_values = [w_1, w_2] if multicomponent else [w_1]
    fig, _ = plot_path_summary(s_ph, fenergy, winding_values, phi_over_phi_0)
    fig.savefig(plot_dir + "path_summary.pdf")
    plt.close(fig)

    fig, _ = plot_path_parameterization(s_gd, s_ph)
    fig.savefig(plot_dir + "path_parameterization.pdf")
    plt.close(fig)

    for legacy_name in ("fenergy.pdf", "fenergy-N.pdf", "Phi-N.pdf"):
        legacy_path = plot_dir + legacy_name
        if os.path.exists(legacy_path):
            os.remove(legacy_path)


    # Plotting fields
    # os.makedirs(plot_dir + "psi_1/", exist_ok = True)
    # os.makedirs(plot_dir + "psi_2/", exist_ok = True)
    #os.makedirs(plot_dir + "psi_3D/", exist_ok = True)
    # os.makedirs(plot_dir + "magnetic_field/", exist_ok = True)
    # os.makedirs(plot_dir + "magnetic_field_3D/", exist_ok = True)
    # os.makedirs(plot_dir + "current_field_1/", exist_ok = True)
    # os.makedirs(plot_dir + "current_field_2/", exist_ok = True)

    if multicomponent:
        if mgl_plt:
            os.makedirs(plot_dir + "all/", exist_ok = True)
        if pseudospin_plt:
            os.makedirs(plot_dir + "pseudospin/", exist_ok = True)
    else:
        os.makedirs(plot_dir + "all/", exist_ok = True)

    #fig, ax = plot_single(x, y, fenergy, psi_abs*sc_mask, b*comp_mask, j_x_1, j_y_1)
    #fig.savefig(plot_dir + "single.png", dpi=500)


    # b_max = np.ceil(100*np.nanmax(b))/100.0
    # b_min = np.floor(100*np.nanmin(b))/100.0

    for n in tqdm(range(F)):

        str_n = f"{n:03d}"

        # complex_plot(x, y, psi_abs_1[n]*sc_mask, psi_theta_1[n]*sc_mask)
        # plt.savefig(plot_dir + f"psi_1/{str_n }-psi_1.png", bbox_inches="tight")
        # plt.close()

    #    complex_plot_3D(x, y, psi_abs[n]*sc_mask, psi_theta[n]*sc_mask)
    #    plt.savefig(plot_dir + f"psi_3D/{str_n }-psi.png")
    #    plt.close()

        # magnetic_field_plot(x, y, b[n]*comp_mask, b_max, b_min)
        # plt.savefig(plot_dir + f"magnetic_field/{str_n }-magnetic_field.png", bbox_inches="tight")
        # plt.close()

    #    magnetic_field_plot_3D(x, y, b[n]*comp_mask, b_max, b_min)
    #    plt.savefig(plot_dir + f"magnetic_field_3D/{str_n }-magnetic_field_3D.png")
    #    plt.close()

        # current_plot(x, y, j_x_1[n]*sc_mask, j_y_1[n]*sc_mask, 5)
        # plt.savefig(plot_dir + f"current_field_1/{str_n }-current_field_1.png", bbox_inches="tight")
        # plt.close()

        if multicomponent:
            if mgl_plt:
                fig = plot_two_component_frame(
                    n, x, y, fenergy, s_ph, psi_abs_1, psi_abs_2, psi_theta_12, b
                )
                fig.savefig(plot_dir + f"all/{str_n}.png")
                plt.close(fig)

            if pseudospin_plt:
                fig, ax = pseudospin_plot(x, y, psi_abs_1[n], psi_abs_2[n], psi_theta_12[n])
                fig.savefig(plot_dir + f"pseudospin/{str_n}.png")
                plt.close(fig)

        else:
            fig = plot_single_component_frame(n, x, y, fenergy, s_ph, psi_abs_1, b)
            fig.savefig(plot_dir + f"all/{str_n}.png")
            plt.close(fig)

            # complex_plot(x, y, psi_abs_2[n]*sc_mask, psi_theta_2[n]*sc_mask)
            # plt.savefig(plot_dir + f"psi_2/{str_n }-psi_2.png", bbox_inches="tight")
            # plt.close()

            # current_plot(x, y, j_x_2[n]*sc_mask, j_y_2[n]*sc_mask, 5)
            # plt.savefig(plot_dir + f"current_field_2/{str_n }-current_field_2.png", bbox_inches="tight")
            # plt.close()
