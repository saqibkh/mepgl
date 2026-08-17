#include "convergence.hpp"

#include <cmath>
#include <fstream>
#include <limits>

#include <boost/json.hpp>

namespace json = boost::json;

namespace {

// A diverging simulation produces non-finite metrics, which JSON cannot
// represent: NaN has no literal and an infinity would only survive as an
// overflowing exponent. Both become null so the report stays parseable and the
// reader sees an unconverged stage rather than a corrupt file.
json::value number(double value)
{
    if (!std::isfinite(value)) {
        return nullptr;
    }
    return value;
}

json::object sampleObject(const ConvergenceSample &sample)
{
    return {
        {"iteration", sample.iteration},
        {"barrier", number(sample.barrier)},
        {"barrier_delta", number(sample.barrier_delta)},
        {"barrier_threshold", number(sample.barrier_threshold)},
        {"path_delta", number(sample.path_delta)},
        {"path_threshold", number(sample.path_threshold)},
        {"path_scale", number(sample.path_scale)},
        {"criteria_satisfied", sample.criteria_satisfied},
        {"consecutive", sample.consecutive},
        {"converged", sample.converged},
    };
}

json::value criteriaValue(const ConvergenceCriteria &criteria)
{
    if (!criteria.enabled) {
        return nullptr;
    }
    return json::object{
        {"barrier_rtol", number(criteria.barrier_rtol)},
        {"barrier_atol", number(criteria.barrier_atol)},
        {"path_rtol", number(criteria.path_rtol)},
        {"path_atol", number(criteria.path_atol)},
        {"min_iterations", criteria.min_iterations},
        {"patience", criteria.patience},
    };
}

}  // namespace

void writeConvergenceReport(
    const std::string &path, const ConvergenceCriteria &criteria,
    const ConvergenceResult &result, int max_iterations)
{
    if (path.empty()) {
        return;
    }

    json::array history;
    history.reserve(result.history.size());
    for (const ConvergenceSample &sample : result.history) {
        history.push_back(sampleObject(sample));
    }

    const json::object report{
        {"converged", result.converged},
        {"termination_reason", result.termination_reason},
        {"max_iterations", max_iterations},
        {"iterations_completed", result.iterations_completed},
        {"criteria", criteriaValue(criteria)},
        {"final", result.history.empty()
             ? json::value(nullptr)
             : json::value(sampleObject(result.history.back()))},
        {"history", std::move(history)},
    };

    std::ofstream output(path);
    output << json::serialize(report) << '\n';
}
