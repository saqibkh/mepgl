#ifndef MEPGL_CONVERGENCE_HPP
#define MEPGL_CONVERGENCE_HPP

#include <string>
#include <vector>

struct ConvergenceCriteria {
    bool enabled = false;
    double barrier_rtol = 0;
    double barrier_atol = 0;
    double path_rtol = 0;
    double path_atol = 0;
    int min_iterations = 1;
    int patience = 1;
};

struct PathMetrics {
    double delta = 0;
    double current_scale = 0;
    double previous_scale = 0;
};

struct ConvergenceSample {
    int iteration = 0;
    double barrier = 0;
    double barrier_delta = 0;
    double barrier_threshold = 0;
    double path_delta = 0;
    double path_threshold = 0;
    double path_scale = 0;
    bool criteria_satisfied = false;
    int consecutive = 0;
    bool converged = false;
};

struct ConvergenceResult {
    bool converged = false;
    std::string termination_reason = "disabled";
    int iterations_completed = 0;
    std::vector<ConvergenceSample> history;
};

class ConvergenceTracker {
public:
    ConvergenceTracker(const ConvergenceCriteria &criteria, double initial_barrier);
    ConvergenceSample update(int iteration, double barrier, const PathMetrics &path);

private:
    ConvergenceCriteria criteria_;
    double previous_barrier_;
    int consecutive_ = 0;
};

void writeConvergenceReport(const std::string &path,
                            const ConvergenceCriteria &criteria,
                            const ConvergenceResult &result,
                            int max_iterations);

#endif
