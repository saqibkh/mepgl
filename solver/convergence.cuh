#ifndef MEPGL_CONVERGENCE_CUH
#define MEPGL_CONVERGENCE_CUH

#include "convergence.hpp"
#include "real.cuh"

struct ConvergenceWorkspace {
    real *previous_psi_1_abs = nullptr;
    real *previous_psi_2_abs = nullptr;
    real *previous_b = nullptr;
    real2 *previous_j_1 = nullptr;
    real2 *previous_j_2 = nullptr;
    real4 *metric_density = nullptr;
    real4 *metric_sums = nullptr;
};

double pathBarrier(const real *fenergy, int frame_count);

void allocateConvergenceWorkspace(ConvergenceWorkspace &workspace, int frame_count,
                                  int point_count);
void initializeConvergenceWorkspace(ConvergenceWorkspace &workspace, int frame_count,
                                    int point_count, real2 *psi_1, real2 *psi_2,
                                    real *b, real2 *j_1, real2 *j_2,
                                    bool multicomponent);
PathMetrics measurePathChange(ConvergenceWorkspace &workspace, int frame_count,
                              int point_count, real2 *psi_1, real2 *psi_2,
                              real *b, real2 *j_1, real2 *j_2,
                              bool multicomponent, bool fixed_endpoints);
void freeConvergenceWorkspace(ConvergenceWorkspace &workspace);

#endif
