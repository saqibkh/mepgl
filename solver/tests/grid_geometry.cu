// Regression tests for the input-mesh validation in loadGridGeometry.
//
// The validation reconstructs each coordinate as x[0] + ix * dx, so its
// tolerance has to absorb the rounding error that accumulates along an axis.
// A tolerance tied to a single coordinate rejected every stock example mesh in
// single precision while the small gpu-check mesh still passed, so these tests
// pin down an example-scale mesh as well as a genuinely non-uniform one.

#include <cassert>
#include <cmath>
#include <experimental/filesystem>
#include <string>
#include <vector>

#include "cnpy.h"
#include "io.cuh"
#include "real.cuh"

namespace fs = std::experimental::filesystem;

namespace {

// Reproduce numpy.linspace(start, stop, count) bit for bit: the values are
// computed in double precision as start + i * step with an exact final point,
// then stored at the solver's precision.
std::vector<real> linspace(double start, double stop, unsigned int count)
{
    const double step = (stop - start) / static_cast<double>(count - 1);
    std::vector<real> axis(count);
    for (unsigned int i = 0; i < count; ++i) {
        axis[i] = static_cast<real>(start + static_cast<double>(i) * step);
    }
    axis[count - 1] = static_cast<real>(stop);
    return axis;
}

void writeMesh(const std::string &simulation_name, const std::vector<real> &x_axis,
               const std::vector<real> &y_axis)
{
    const size_t Nx = x_axis.size();
    const size_t Ny = y_axis.size();
    std::vector<real> x(Nx * Ny);
    std::vector<real> y(Nx * Ny);
    for (size_t iy = 0; iy < Ny; ++iy) {
        for (size_t ix = 0; ix < Nx; ++ix) {
            x[ix + Nx * iy] = x_axis[ix];
            y[ix + Nx * iy] = y_axis[iy];
        }
    }

    const std::string path = "./simulations/" + simulation_name + "/input_data/";
    fs::create_directories(path);
    cnpy::npy_save(path + "x.npy", x.data(), {Ny, Nx}, "w");
    cnpy::npy_save(path + "y.npy", y.data(), {Ny, Nx}, "w");
}

bool rejectsMesh(const std::string &simulation_name)
{
    try {
        loadGridGeometry(simulation_name);
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

// The mesh of examples/single_component_vortex_entry.py: 201 points over
// [-4, 4], where the coordinates are two orders of magnitude larger than the
// spacing. Reconstructing x[125] from a cancellation-prone adjacent difference
// lands on 0.99999523 instead of 1.0.
void acceptsExampleScaleMesh()
{
    const std::vector<real> axis = linspace(-4.0, 4.0, 201);
    writeMesh("grid_example_scale", axis, axis);

    const GridGeometry grid = loadGridGeometry("grid_example_scale");
    assert(grid.nx == 201);
    assert(grid.ny == 201);
    assert(std::abs(static_cast<double>(grid.spacing_x) - 0.04) < 1e-6);
    assert(std::abs(static_cast<double>(grid.spacing_y) - 0.04) < 1e-6);
}

// A rectangular mesh with distinct spacings and an off-centre origin, which
// stresses the two axes independently.
void acceptsRectangularMesh()
{
    writeMesh("grid_rectangular", linspace(-12.0, 4.0, 401), linspace(3.0, 9.0, 97));

    const GridGeometry grid = loadGridGeometry("grid_rectangular");
    assert(grid.nx == 401);
    assert(grid.ny == 97);
    assert(std::abs(static_cast<double>(grid.spacing_x) - 0.04) < 1e-6);
    assert(std::abs(static_cast<double>(grid.spacing_y) - 0.0625) < 1e-6);
}

// Loosening the tolerance must not let a non-uniform mesh through: a single
// displaced interior point is still O(dx) away from the uniform grid.
void rejectsNonUniformMesh()
{
    std::vector<real> axis = linspace(-4.0, 4.0, 201);
    std::vector<real> displaced = axis;
    displaced[100] = static_cast<real>(static_cast<double>(displaced[100]) + 0.02);
    writeMesh("grid_non_uniform_x", displaced, axis);
    assert(rejectsMesh("grid_non_uniform_x"));

    writeMesh("grid_non_uniform_y", axis, displaced);
    assert(rejectsMesh("grid_non_uniform_y"));
}

// A descending or degenerate axis is not a valid mesh either.
void rejectsNonIncreasingMesh()
{
    const std::vector<real> axis = linspace(-4.0, 4.0, 201);
    writeMesh("grid_descending", linspace(4.0, -4.0, 201), axis);
    assert(rejectsMesh("grid_descending"));

    writeMesh("grid_constant", std::vector<real>(201, static_cast<real>(1)), axis);
    assert(rejectsMesh("grid_constant"));
}

}  // namespace

int main()
{
    acceptsExampleScaleMesh();
    acceptsRectangularMesh();
    rejectsNonUniformMesh();
    rejectsNonIncreasingMesh();
    return 0;
}
