#include "convergence.hpp"

#include <algorithm>
#include <cmath>

ConvergenceTracker::ConvergenceTracker(
    const ConvergenceCriteria &criteria, double initial_barrier)
    : criteria_(criteria), previous_barrier_(initial_barrier)
{
}

ConvergenceSample ConvergenceTracker::update(
    int iteration, double barrier, const PathMetrics &path)
{
    ConvergenceSample sample;
    sample.iteration = iteration;
    sample.barrier = barrier;
    sample.barrier_delta = std::abs(barrier - previous_barrier_);
    sample.barrier_threshold = criteria_.barrier_atol + criteria_.barrier_rtol
        * std::max(std::abs(barrier), std::abs(previous_barrier_));
    sample.path_delta = path.delta;
    sample.path_scale = std::max(path.current_scale, path.previous_scale);
    sample.path_threshold = criteria_.path_atol
        + criteria_.path_rtol * sample.path_scale;

    const bool residuals_satisfied =
        sample.barrier_delta <= sample.barrier_threshold
        && sample.path_delta <= sample.path_threshold;
    sample.criteria_satisfied =
        iteration >= criteria_.min_iterations && residuals_satisfied;
    consecutive_ = sample.criteria_satisfied ? consecutive_ + 1 : 0;
    sample.consecutive = consecutive_;
    sample.converged = consecutive_ >= criteria_.patience;
    previous_barrier_ = barrier;
    return sample;
}
