#include <algorithm>
#include <cmath>
#include <experimental/filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "cnpy.h"
#include "io.cuh"
#include "real.cuh"

namespace fs = std::experimental::filesystem;

namespace {

std::string simulationPath(const std::string &simulation_name)
{
    return "./simulations/" + simulation_name + "/";
}

std::string inputPath(const std::string &simulation_name)
{
    return simulationPath(simulation_name) + "input_data/";
}

void requireGridShape(const cnpy::NpyArray &array, unsigned int Nx,
                      unsigned int Ny, const std::string &name)
{
    if (array.shape.size() != 2 || array.shape[0] != Ny || array.shape[1] != Nx) {
        throw std::runtime_error(name + " must have shape (Ny, Nx)");
    }
}

}  // namespace

GridGeometry loadGridGeometry(const std::string &simulation_name)
{
    const std::string path = inputPath(simulation_name);
    cnpy::NpyArray x_arr = cnpy::npy_load(path + "x.npy");
    cnpy::NpyArray y_arr = cnpy::npy_load(path + "y.npy");

    if (x_arr.shape.size() != 2 || y_arr.shape != x_arr.shape ||
        x_arr.shape[0] < 2 || x_arr.shape[1] < 2) {
        throw std::runtime_error(
            "x.npy and y.npy must have equal two-dimensional shapes of at least 2 by 2");
    }
    if (x_arr.word_size != sizeof(real) || y_arr.word_size != sizeof(real)) {
        throw std::runtime_error(
            "coordinate precision does not match the selected solver build");
    }

    const unsigned int Ny = static_cast<unsigned int>(x_arr.shape[0]);
    const unsigned int Nx = static_cast<unsigned int>(x_arr.shape[1]);
    const real *x = x_arr.data<real>();
    const real *y = y_arr.data<real>();
    // Derive the spacing from the full axis span. A single adjacent difference
    // loses precision to cancellation when the coordinates are large compared to
    // the spacing, which biases both this check and the finite differences.
    const real x_span = x[Nx - 1] - x[0];
    const real y_span = y[static_cast<size_t>(Nx) * (Ny - 1)] - y[0];
    const real dx = x_span / static_cast<real>(Nx - 1);
    const real dy = y_span / static_cast<real>(Ny - 1);
    if (!(dx > 0) || !(dy > 0)) {
        throw std::runtime_error("grid coordinates must increase along x and y");
    }

    // Reconstructing a coordinate as x[0] + ix * dx accumulates the rounding
    // error of dx along the axis, so the tolerance must scale with the grid
    // extent rather than with a single coordinate. Genuine non-uniformity is
    // O(dx), which stays far above this bound for any practical mesh.
    const real epsilon = std::numeric_limits<real>::epsilon();
    const real x_tolerance = 32 * epsilon * std::max<real>(1, std::abs(x[0]) + x_span);
    const real y_tolerance = 32 * epsilon * std::max<real>(1, std::abs(y[0]) + y_span);
    for (unsigned int iy = 0; iy < Ny; ++iy) {
        for (unsigned int ix = 0; ix < Nx; ++ix) {
            const size_t idx = ix + Nx * iy;
            const real expected_x = x[0] + ix * dx;
            const real expected_y = y[0] + iy * dy;
            if (std::abs(x[idx] - expected_x) > x_tolerance ||
                std::abs(y[idx] - expected_y) > y_tolerance) {
                throw std::runtime_error(
                    "x.npy and y.npy must define a uniform Cartesian (Ny, Nx) mesh");
            }
        }
    }
    return {Nx, Ny, dx, dy};
}

void loadInput(std::string simulation_name, unsigned int F, unsigned int Nx,
               unsigned int Ny, real2 *r, int *comp_domain, int *sc_domain,
               real *a_1, real *b_1, real *m_xx_1, real *m_yy_1,
               real *a_2, real *b_2, real *m_xx_2, real *m_yy_2, real *h,
               real *q_1, real *q_2, real *eta, real *gamma, real *delta,
               real2 *psi_1, real2 *psi_2, real2 *a, bool multicomponent)
{
    const std::string path = inputPath(simulation_name);
    const size_t size = static_cast<size_t>(Nx) * Ny;

    cnpy::NpyArray x_arr = cnpy::npy_load(path + "x.npy");
    cnpy::NpyArray y_arr = cnpy::npy_load(path + "y.npy");
    const real *x = x_arr.data<real>();
    const real *y = y_arr.data<real>();
    for (size_t idx = 0; idx < size; ++idx) {
        r[idx] = {x[idx], y[idx]};
    }

    cnpy::NpyArray comp_arr = cnpy::npy_load(path + "comp_domain.npy");
    cnpy::NpyArray sc_arr = cnpy::npy_load(path + "sc_domain.npy");
    cnpy::NpyArray a_1_arr = cnpy::npy_load(path + "a_1.npy");
    cnpy::NpyArray b_1_arr = cnpy::npy_load(path + "b_1.npy");
    cnpy::NpyArray m_xx_1_arr = cnpy::npy_load(path + "m_xx_1.npy");
    cnpy::NpyArray m_yy_1_arr = cnpy::npy_load(path + "m_yy_1.npy");
    cnpy::NpyArray a_2_arr = cnpy::npy_load(path + "a_2.npy");
    cnpy::NpyArray b_2_arr = cnpy::npy_load(path + "b_2.npy");
    cnpy::NpyArray m_xx_2_arr = cnpy::npy_load(path + "m_xx_2.npy");
    cnpy::NpyArray m_yy_2_arr = cnpy::npy_load(path + "m_yy_2.npy");
    cnpy::NpyArray h_arr = cnpy::npy_load(path + "h.npy");

    requireGridShape(comp_arr, Nx, Ny, "comp_domain.npy");
    requireGridShape(sc_arr, Nx, Ny, "sc_domain.npy");
    requireGridShape(a_1_arr, Nx, Ny, "a_1.npy");
    requireGridShape(b_1_arr, Nx, Ny, "b_1.npy");
    requireGridShape(m_xx_1_arr, Nx, Ny, "m_xx_1.npy");
    requireGridShape(m_yy_1_arr, Nx, Ny, "m_yy_1.npy");
    requireGridShape(a_2_arr, Nx, Ny, "a_2.npy");
    requireGridShape(b_2_arr, Nx, Ny, "b_2.npy");
    requireGridShape(m_xx_2_arr, Nx, Ny, "m_xx_2.npy");
    requireGridShape(m_yy_2_arr, Nx, Ny, "m_yy_2.npy");
    requireGridShape(h_arr, Nx, Ny, "h.npy");

    std::copy_n(comp_arr.data<int>(), size, comp_domain);
    std::copy_n(sc_arr.data<int>(), size, sc_domain);
    std::copy_n(a_1_arr.data<real>(), size, a_1);
    std::copy_n(b_1_arr.data<real>(), size, b_1);
    std::copy_n(m_xx_1_arr.data<real>(), size, m_xx_1);
    std::copy_n(m_yy_1_arr.data<real>(), size, m_yy_1);
    std::copy_n(a_2_arr.data<real>(), size, a_2);
    std::copy_n(b_2_arr.data<real>(), size, b_2);
    std::copy_n(m_xx_2_arr.data<real>(), size, m_xx_2);
    std::copy_n(m_yy_2_arr.data<real>(), size, m_yy_2);
    std::copy_n(h_arr.data<real>(), size, h);

    cnpy::NpyArray q_arr = cnpy::npy_load(path + "q.npy");
    real *q = q_arr.data<real>();
    *q_1 = q[0];
    *q_2 = q[1];
    *eta = q[2];
    *gamma = q[3];
    *delta = q[4];

    for (unsigned int n = 0; n < F; ++n) {
        const std::string frame_path = path + std::to_string(n) + "/";
        cnpy::NpyArray ax_arr = cnpy::npy_load(frame_path + "ax.npy");
        cnpy::NpyArray ay_arr = cnpy::npy_load(frame_path + "ay.npy");
        cnpy::NpyArray u_1_arr = cnpy::npy_load(frame_path + "u_1.npy");
        cnpy::NpyArray v_1_arr = cnpy::npy_load(frame_path + "v_1.npy");
        requireGridShape(ax_arr, Nx, Ny, "ax.npy");
        requireGridShape(ay_arr, Nx, Ny, "ay.npy");
        requireGridShape(u_1_arr, Nx, Ny, "u_1.npy");
        requireGridShape(v_1_arr, Nx, Ny, "v_1.npy");
        real *ax = ax_arr.data<real>();
        real *ay = ay_arr.data<real>();
        real *u_1 = u_1_arr.data<real>();
        real *v_1 = v_1_arr.data<real>();

        cnpy::NpyArray u_2_arr;
        cnpy::NpyArray v_2_arr;
        real *u_2 = nullptr;
        real *v_2 = nullptr;
        if (multicomponent) {
            u_2_arr = cnpy::npy_load(frame_path + "u_2.npy");
            v_2_arr = cnpy::npy_load(frame_path + "v_2.npy");
            requireGridShape(u_2_arr, Nx, Ny, "u_2.npy");
            requireGridShape(v_2_arr, Nx, Ny, "v_2.npy");
            u_2 = u_2_arr.data<real>();
            v_2 = v_2_arr.data<real>();
        }

        const size_t offset = size * n;
        for (size_t idx = 0; idx < size; ++idx) {
            a[offset + idx] = {ax[idx], ay[idx]};
            psi_1[offset + idx] = {u_1[idx], v_1[idx]};
            if (multicomponent) {
                psi_2[offset + idx] = {u_2[idx], v_2[idx]};
            }
        }
    }
}

void saveOutput(std::string simulation_name, unsigned int F, unsigned int Nx,
                unsigned int Ny, real2 *r, int *comp_domain, int *sc_domain,
                real *a_1, real *b_1, real *m_xx_1, real *m_yy_1,
                real *a_2, real *b_2, real *m_xx_2, real *m_yy_2, real *h,
                real *q_1, real *q_2, real *eta, real *gamma, real *delta,
                real2 *psi_1, real2 *psi_2, real2 *a,
                real2 *j_1, real2 *j_2, real *b,
                real *fenergy, real *s, real *s_jb, bool multicomponent)
{
    const std::string path = "./simulations/" + simulation_name + "/output_data/";
    fs::create_directories(path);
    const size_t size = static_cast<size_t>(Nx) * Ny;
    const std::vector<size_t> grid_shape = {Ny, Nx};

    cnpy::npy_save(path + "fenergy.npy", fenergy, {F}, "w");
    cnpy::npy_save(path + "s.npy", s, {F}, "w");
    cnpy::npy_save(path + "s_jb.npy", s_jb, {F}, "w");

    real q[5] = {*q_1, *q_2, *eta, *gamma, *delta};
    cnpy::npy_save(path + "q.npy", q, {5}, "w");

    std::vector<real> first(size);
    std::vector<real> second(size);
    for (size_t idx = 0; idx < size; ++idx) {
        first[idx] = r[idx].x;
        second[idx] = r[idx].y;
    }
    cnpy::npy_save(path + "x.npy", first.data(), grid_shape, "w");
    cnpy::npy_save(path + "y.npy", second.data(), grid_shape, "w");
    cnpy::npy_save(path + "comp_domain.npy", comp_domain, grid_shape, "w");
    cnpy::npy_save(path + "sc_domain.npy", sc_domain, grid_shape, "w");
    cnpy::npy_save(path + "a_1.npy", a_1, grid_shape, "w");
    cnpy::npy_save(path + "b_1.npy", b_1, grid_shape, "w");
    cnpy::npy_save(path + "m_xx_1.npy", m_xx_1, grid_shape, "w");
    cnpy::npy_save(path + "m_yy_1.npy", m_yy_1, grid_shape, "w");
    cnpy::npy_save(path + "a_2.npy", a_2, grid_shape, "w");
    cnpy::npy_save(path + "b_2.npy", b_2, grid_shape, "w");
    cnpy::npy_save(path + "m_xx_2.npy", m_xx_2, grid_shape, "w");
    cnpy::npy_save(path + "m_yy_2.npy", m_yy_2, grid_shape, "w");
    cnpy::npy_save(path + "h.npy", h, grid_shape, "w");

    std::vector<real> third(size);
    std::vector<real> fourth(size);
    for (unsigned int n = 0; n < F; ++n) {
        const std::string frame_path = path + std::to_string(n) + "/";
        fs::create_directories(frame_path);
        const size_t offset = size * n;
        for (size_t idx = 0; idx < size; ++idx) {
            first[idx] = psi_1[offset + idx].x;
            second[idx] = psi_1[offset + idx].y;
            third[idx] = a[offset + idx].x;
            fourth[idx] = a[offset + idx].y;
        }
        cnpy::npy_save(frame_path + "u_1.npy", first.data(), grid_shape, "w");
        cnpy::npy_save(frame_path + "v_1.npy", second.data(), grid_shape, "w");
        cnpy::npy_save(frame_path + "ax.npy", third.data(), grid_shape, "w");
        cnpy::npy_save(frame_path + "ay.npy", fourth.data(), grid_shape, "w");

        if (multicomponent) {
            for (size_t idx = 0; idx < size; ++idx) {
                first[idx] = psi_2[offset + idx].x;
                second[idx] = psi_2[offset + idx].y;
            }
            cnpy::npy_save(frame_path + "u_2.npy", first.data(), grid_shape, "w");
            cnpy::npy_save(frame_path + "v_2.npy", second.data(), grid_shape, "w");
        }

        for (size_t idx = 0; idx < size; ++idx) {
            first[idx] = j_1[offset + idx].x;
            second[idx] = j_1[offset + idx].y;
            third[idx] = b[offset + idx];
        }
        cnpy::npy_save(frame_path + "jx_1.npy", first.data(), grid_shape, "w");
        cnpy::npy_save(frame_path + "jy_1.npy", second.data(), grid_shape, "w");
        cnpy::npy_save(frame_path + "b.npy", third.data(), grid_shape, "w");

        if (multicomponent) {
            for (size_t idx = 0; idx < size; ++idx) {
                first[idx] = j_2[offset + idx].x;
                second[idx] = j_2[offset + idx].y;
            }
            cnpy::npy_save(frame_path + "jx_2.npy", first.data(), grid_shape, "w");
            cnpy::npy_save(frame_path + "jy_2.npy", second.data(), grid_shape, "w");
        }
    }
}

void saveStats(std::string simulation_name, unsigned int F, unsigned int itermax,
               real *fenergy, real *g_norm2)
{
    const std::string path = "./simulations/" + simulation_name + "/output_data/";
    fs::create_directories(path);
    cnpy::npy_save(path + "-energy.npy", fenergy, {F, itermax}, "w");
    cnpy::npy_save(path + "-g_norm2.npy", g_norm2, {F, itermax}, "w");
}

void saveEnergyTrace(const std::string &simulation_name, const real *fenergy,
                     unsigned int F)
{
    const std::string path = simulationPath(simulation_name);
    fs::create_directories(path);

    // The trace is rewritten every outer iteration while a reader may be
    // polling it, so stage it and rename: the reader then sees either the
    // previous or the current path, never a half-written one.
    const std::string final_path = path + "energy.csv";
    const std::string staged_path = final_path + ".tmp";
    {
        std::ofstream output(staged_path);
        output << std::scientific;
        for (unsigned int n = 0; n + 1 < F; ++n) {
            output << fenergy[n] << ",";
        }
        if (F > 0) {
            output << fenergy[F - 1];
        }
    }
    fs::rename(staged_path, final_path);
}
