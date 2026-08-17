#include <cassert>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

#include <boost/json.hpp>

#include "convergence.hpp"

namespace json = boost::json;

namespace {

json::value readReport(const std::string &path)
{
    std::ifstream input(path);
    std::ostringstream contents;
    contents << input.rdbuf();
    return json::parse(contents.str());
}

}  // namespace

int main()
{
    ConvergenceCriteria criteria;
    criteria.enabled = true;
    criteria.barrier_atol = 0.1;
    criteria.path_atol = 0.1;
    criteria.min_iterations = 2;
    criteria.patience = 2;

    ConvergenceTracker tracker(criteria, 10.0);
    const PathMetrics passing_path{0.01, 1.0, 1.0};

    const auto first = tracker.update(1, 10.01, passing_path);
    assert(!first.criteria_satisfied);
    assert(first.consecutive == 0);

    const auto second = tracker.update(2, 10.02, passing_path);
    assert(second.criteria_satisfied);
    assert(second.consecutive == 1);
    assert(!second.converged);

    const auto third = tracker.update(3, 10.03, passing_path);
    assert(third.criteria_satisfied);
    assert(third.consecutive == 2);
    assert(third.converged);

    ConvergenceTracker reset_tracker(criteria, 10.0);
    reset_tracker.update(2, 10.01, passing_path);
    const PathMetrics failing_path{0.2, 1.0, 1.0};
    const auto reset = reset_tracker.update(3, 10.02, failing_path);
    assert(!reset.criteria_satisfied);
    assert(reset.consecutive == 0);

    ConvergenceResult result;
    result.converged = true;
    result.termination_reason = "converged";
    result.iterations_completed = 3;
    result.history = {first, second, third};
    const std::string report_path = "mepgl-convergence-report-test.json";
    writeConvergenceReport(report_path, criteria, result, 7);
    json::object report = readReport(report_path).as_object();
    // The Python frontend type-checks these fields, so numbers and booleans must
    // survive as JSON numbers and booleans rather than as quoted strings.
    assert(report.at("max_iterations").as_int64() == 7);
    assert(report.at("converged").as_bool());
    assert(report.at("termination_reason").as_string() == "converged");
    assert(report.at("final").as_object().at("iteration").as_int64() == 3);
    assert(report.at("criteria").as_object().at("patience").as_int64() == 2);
    assert(report.at("history").as_array().size() == 3);
    std::remove(report_path.c_str());

    // A diverging simulation yields non-finite metrics. JSON cannot represent
    // those, so the report must fall back to null and stay parseable.
    ConvergenceTracker diverging_tracker(criteria, 10.0);
    const double infinity = std::numeric_limits<double>::infinity();
    const PathMetrics diverging_path{
        std::numeric_limits<double>::quiet_NaN(), infinity, infinity};
    const auto diverged = diverging_tracker.update(2, infinity, diverging_path);
    assert(!diverged.criteria_satisfied);

    ConvergenceResult diverging_result;
    diverging_result.termination_reason = "iteration_limit";
    diverging_result.iterations_completed = 2;
    diverging_result.history = {diverged};
    writeConvergenceReport(report_path, criteria, diverging_result, 7);
    json::object diverging_report = readReport(report_path).as_object();
    assert(!diverging_report.at("converged").as_bool());
    const json::object &final = diverging_report.at("final").as_object();
    assert(final.at("barrier").is_null());
    assert(final.at("path_delta").is_null());
    assert(final.at("iteration").as_int64() == 2);
    std::remove(report_path.c_str());

    // An empty history still has to produce a well-formed report.
    ConvergenceResult empty_result;
    writeConvergenceReport(report_path, criteria, empty_result, 7);
    json::object empty_report = readReport(report_path).as_object();
    assert(empty_report.at("final").is_null());
    assert(empty_report.at("history").as_array().empty());
    std::remove(report_path.c_str());

    // With the criteria disabled the report records no criteria at all.
    ConvergenceCriteria disabled;
    writeConvergenceReport(report_path, disabled, empty_result, 7);
    assert(readReport(report_path).as_object().at("criteria").is_null());
    std::remove(report_path.c_str());
}
