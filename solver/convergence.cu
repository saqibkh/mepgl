#include "convergence.cuh"

#include <algorithm>
#include <cmath>

#include "gpu_errors.cuh"
#include "parallel_sum.cuh"

namespace {

__device__ inline real squared(real value)
{
    return value * value;
}

__global__ void initializeSnapshot(
    int point_count, real2 *psi_1, real2 *psi_2, real *b,
    real2 *j_1, real2 *j_2, real *previous_psi_1_abs,
    real *previous_psi_2_abs, real *previous_b, real2 *previous_j_1,
    real2 *previous_j_2, bool multicomponent)
{
    const int spatial_index = blockDim.x * blockIdx.x + threadIdx.x;
    if (spatial_index >= point_count) {
        return;
    }
    const int index = spatial_index + blockIdx.y * point_count;
    previous_psi_1_abs[index] = sqrt(
        squared(psi_1[index].x) + squared(psi_1[index].y));
    previous_b[index] = b[index];
    previous_j_1[index] = j_1[index];
    if (multicomponent) {
        previous_psi_2_abs[index] = sqrt(
            squared(psi_2[index].x) + squared(psi_2[index].y));
        previous_j_2[index] = j_2[index];
    }
}

__device__ inline void accumulateScalar(
    real current, real previous, real &difference_squared,
    real &current_squared, real &previous_squared)
{
    difference_squared += squared(current - previous);
    current_squared += squared(current);
    previous_squared += squared(previous);
}

__global__ void measureSnapshotChange(
    int point_count, int frame_count, real2 *psi_1, real2 *psi_2, real *b,
    real2 *j_1, real2 *j_2, real *previous_psi_1_abs,
    real *previous_psi_2_abs, real *previous_b, real2 *previous_j_1,
    real2 *previous_j_2, real4 *metric_density, bool multicomponent,
    bool fixed_endpoints)
{
    const int spatial_index = blockDim.x * blockIdx.x + threadIdx.x;
    if (spatial_index >= point_count) {
        return;
    }
    const int frame = blockIdx.y;
    const int index = spatial_index + frame * point_count;

    const real psi_1_abs = sqrt(
        squared(psi_1[index].x) + squared(psi_1[index].y));
    const real psi_2_abs = multicomponent
        ? sqrt(squared(psi_2[index].x) + squared(psi_2[index].y))
        : 0;

    real difference_squared = 0;
    real current_squared = 0;
    real previous_squared = 0;
    const bool include_frame = !fixed_endpoints || (frame > 0 && frame < frame_count - 1);
    if (include_frame) {
        accumulateScalar(psi_1_abs, previous_psi_1_abs[index],
                         difference_squared, current_squared, previous_squared);
        accumulateScalar(b[index], previous_b[index],
                         difference_squared, current_squared, previous_squared);
        accumulateScalar(j_1[index].x, previous_j_1[index].x,
                         difference_squared, current_squared, previous_squared);
        accumulateScalar(j_1[index].y, previous_j_1[index].y,
                         difference_squared, current_squared, previous_squared);
        if (multicomponent) {
            accumulateScalar(psi_2_abs, previous_psi_2_abs[index],
                             difference_squared, current_squared, previous_squared);
            accumulateScalar(j_2[index].x, previous_j_2[index].x,
                             difference_squared, current_squared, previous_squared);
            accumulateScalar(j_2[index].y, previous_j_2[index].y,
                             difference_squared, current_squared, previous_squared);
        }
    }

    metric_density[index].x = difference_squared;
    metric_density[index].y = current_squared;
    metric_density[index].z = previous_squared;
    metric_density[index].w = 0;

    previous_psi_1_abs[index] = psi_1_abs;
    previous_b[index] = b[index];
    previous_j_1[index] = j_1[index];
    if (multicomponent) {
        previous_psi_2_abs[index] = psi_2_abs;
        previous_j_2[index] = j_2[index];
    }
}

}  // namespace

double pathBarrier(const real *fenergy, int frame_count)
{
    double maximum = fenergy[0];
    for (int frame = 1; frame < frame_count; ++frame) {
        maximum = std::max(maximum, static_cast<double>(fenergy[frame]));
    }
    const double endpoint_minimum = std::min(
        static_cast<double>(fenergy[0]),
        static_cast<double>(fenergy[frame_count - 1]));
    return maximum - endpoint_minimum;
}

void allocateConvergenceWorkspace(
    ConvergenceWorkspace &workspace, int frame_count, int point_count)
{
    const size_t scalar_size = frame_count * point_count * sizeof(real);
    const size_t vector_size = frame_count * point_count * sizeof(real2);
    MEPGL_GPU_CHECK(cudaMalloc(&workspace.previous_psi_1_abs, scalar_size));
    MEPGL_GPU_CHECK(cudaMalloc(&workspace.previous_psi_2_abs, scalar_size));
    MEPGL_GPU_CHECK(cudaMalloc(&workspace.previous_b, scalar_size));
    MEPGL_GPU_CHECK(cudaMalloc(&workspace.previous_j_1, vector_size));
    MEPGL_GPU_CHECK(cudaMalloc(&workspace.previous_j_2, vector_size));
    MEPGL_GPU_CHECK(cudaMalloc(
        &workspace.metric_density, frame_count * point_count * sizeof(real4)));
    MEPGL_GPU_CHECK(cudaMallocManaged(
        &workspace.metric_sums, frame_count * sizeof(real4)));
}

void initializeConvergenceWorkspace(
    ConvergenceWorkspace &workspace, int frame_count, int point_count,
    real2 *psi_1, real2 *psi_2, real *b, real2 *j_1, real2 *j_2,
    bool multicomponent)
{
    constexpr int block_size = 256;
    const int grid_size = (point_count + block_size - 1) / block_size;
    initializeSnapshot<<<dim3(grid_size, frame_count), block_size>>>(
        point_count, psi_1, psi_2, b, j_1, j_2,
        workspace.previous_psi_1_abs, workspace.previous_psi_2_abs,
        workspace.previous_b, workspace.previous_j_1, workspace.previous_j_2,
        multicomponent);
    MEPGL_GPU_CHECK(cudaDeviceSynchronize());
}

PathMetrics measurePathChange(
    ConvergenceWorkspace &workspace, int frame_count, int point_count,
    real2 *psi_1, real2 *psi_2, real *b, real2 *j_1, real2 *j_2,
    bool multicomponent, bool fixed_endpoints)
{
    constexpr int block_size = 256;
    const int grid_size = (point_count + block_size - 1) / block_size;
    measureSnapshotChange<<<dim3(grid_size, frame_count), block_size>>>(
        point_count, frame_count, psi_1, psi_2, b, j_1, j_2,
        workspace.previous_psi_1_abs, workspace.previous_psi_2_abs,
        workspace.previous_b, workspace.previous_j_1, workspace.previous_j_2,
        workspace.metric_density, multicomponent, fixed_endpoints);
    MEPGL_GPU_CHECK(cudaDeviceSynchronize());
    parallel_sum::sumArrayF4(
        workspace.metric_density, workspace.metric_sums, frame_count, point_count);
    MEPGL_GPU_CHECK(cudaDeviceSynchronize());

    const int first_frame = fixed_endpoints ? 1 : 0;
    const int last_frame = fixed_endpoints ? frame_count - 1 : frame_count;
    double difference_squared = 0;
    double current_squared = 0;
    double previous_squared = 0;
    for (int frame = first_frame; frame < last_frame; ++frame) {
        difference_squared += workspace.metric_sums[frame].x;
        current_squared += workspace.metric_sums[frame].y;
        previous_squared += workspace.metric_sums[frame].z;
    }
    const int component_count = multicomponent ? 7 : 4;
    const double sample_count =
        static_cast<double>(last_frame - first_frame) * point_count * component_count;
    return {
        std::sqrt(difference_squared / sample_count),
        std::sqrt(current_squared / sample_count),
        std::sqrt(previous_squared / sample_count),
    };
}

void freeConvergenceWorkspace(ConvergenceWorkspace &workspace)
{
    MEPGL_GPU_CHECK(cudaFree(workspace.previous_psi_1_abs));
    MEPGL_GPU_CHECK(cudaFree(workspace.previous_psi_2_abs));
    MEPGL_GPU_CHECK(cudaFree(workspace.previous_b));
    MEPGL_GPU_CHECK(cudaFree(workspace.previous_j_1));
    MEPGL_GPU_CHECK(cudaFree(workspace.previous_j_2));
    MEPGL_GPU_CHECK(cudaFree(workspace.metric_density));
    MEPGL_GPU_CHECK(cudaFree(workspace.metric_sums));
}
