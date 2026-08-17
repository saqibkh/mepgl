#include "options.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>

#include <boost/program_options.hpp>

#include "build_config.hpp"

namespace po = boost::program_options;

namespace {

void printVersion()
{
    std::cout << "mepgl-solver " << MEPGL_VERSION << '\n';
}

void printBuildInfo()
{
#ifdef MEPGL_DOUBLE_PRECISION
    constexpr const char *precision = "double";
#else
    constexpr const char *precision = "single";
#endif

    std::cout
        << "{\"version\":\"" << MEPGL_VERSION
        << "\",\"precision\":\"" << precision
        << "\",\"cuda_architectures\":\"" << MEPGL_CUDA_ARCHITECTURES
        << "\",\"features\":[\"convergence-reporting\",\"fixed-endpoints\","
           "\"max-iterations\",\"rectangular-grids\"]}\n";
}

}  // namespace

SolverOptions parseSolverOptions(int argc, const char *argv[])
{
    SolverOptions options;
    int legacy_iterations = 0;
    po::options_description description{"Options"};
    description.add_options()
        ("help,h", "Help screen")
        ("version", "Print the solver version")
        ("build-info", "Print machine-readable solver build information")
        ("simname", po::value<std::string>(&options.simulation_name)->required(),
            "Simulation name")
        ("mode", po::value<char>(&options.mode)->required(), "Mode selected (M, S, L, C)")
        ("Fin", po::value<int>(&options.frames_in)->required(),
            "Number of frames of the input guess")
        ("Fout", po::value<int>(&options.frames_out)->required(),
            "Number of frames of the output")
        ("max-iterations", po::value<int>(&options.max_iterations),
            "Maximum number of outer iterations")
        ("iterations", po::value<int>(&legacy_iterations),
            "Deprecated alias for --max-iterations")
        ("relaxation-steps", po::value<int>(&options.relaxation_steps)->default_value(25),
            "Initial relaxation steps")
        ("device", po::value<int>(&options.device_number)->default_value(0),
            "CUDA device number")
        ("multicomponent", po::bool_switch(&options.multicomponent),
            "Request a multicomponent solver")
        ("thin-film", po::bool_switch(&options.thin_film), "Request a thin-film solver")
        ("double-precision", po::bool_switch(&options.double_precision),
            "Request a double-precision solver")
        ("fixed-endpoints", po::bool_switch(&options.fixed_endpoints),
            "Keep the first and last path frames fixed")
        ("convergence", po::bool_switch(&options.convergence.enabled),
            "Stop when barrier and gauge-invariant path criteria are satisfied")
        ("barrier-rtol",
            po::value<double>(&options.convergence.barrier_rtol)->default_value(0),
            "Relative barrier tolerance")
        ("barrier-atol",
            po::value<double>(&options.convergence.barrier_atol)->default_value(0),
            "Absolute barrier tolerance")
        ("path-rtol", po::value<double>(&options.convergence.path_rtol)->default_value(0),
            "Relative gauge-invariant path tolerance")
        ("path-atol", po::value<double>(&options.convergence.path_atol)->default_value(0),
            "Absolute gauge-invariant path tolerance")
        ("min-iterations",
            po::value<int>(&options.convergence.min_iterations)->default_value(1),
            "Minimum outer iterations before convergence")
        ("patience", po::value<int>(&options.convergence.patience)->default_value(1),
            "Required consecutive converged iterations")
        ("convergence-report", po::value<std::string>(&options.convergence_report),
            "Path for a machine-readable convergence report");

    po::variables_map variables;
    try {
        po::store(parse_command_line(argc, argv, description), variables);
        if (variables.count("version")) {
            printVersion();
            std::exit(0);
        }
        if (variables.count("build-info")) {
            printBuildInfo();
            std::exit(0);
        }
        if (variables.count("help")) {
            std::cout << description << '\n';
            std::exit(0);
        }
        po::notify(variables);
        if (variables.count("max-iterations") && variables.count("iterations")) {
            throw OptionsError(
                "Specify --max-iterations only; do not combine it with --iterations.");
        }
        if (variables.count("iterations")) {
            options.max_iterations = legacy_iterations;
        } else if (!variables.count("max-iterations")) {
            throw OptionsError("the option '--max-iterations' is required");
        }
    } catch (const po::error &error) {
        throw OptionsError(error.what());
    }
    return options;
}

void validateSolverOptions(
    const SolverOptions &options, bool compiled_double_precision)
{
    if (options.frames_in < 2 || options.frames_out < 2 || options.max_iterations < 1) {
        throw OptionsError(
            "Fin, Fout, and max-iterations must be positive, with at least two frames.");
    }
    if (options.relaxation_steps < 1) {
        throw OptionsError("Relaxation steps must be positive.");
    }
    // An unrecognized mode used to relax nothing at all, and a zero residual
    // reads to the convergence tracker as a converged path, so reject it here
    // rather than let the stage report success for a no-op.
    if (options.mode != 'M' && options.mode != 'S' && options.mode != 'L'
        && options.mode != 'C') {
        throw OptionsError("Mode must be one of M, S, L, or C.");
    }
    if (options.double_precision != compiled_double_precision) {
        throw OptionsError(
            "The requested precision does not match this solver build. Use the "
            "matching mepgl-solver-f32/mepgl-solver-f64 executable.");
    }
    if (!options.convergence_report.empty() && options.convergence_report[0] != '/') {
        throw OptionsError("The convergence report path must be absolute.");
    }
    if (!options.convergence.enabled) {
        return;
    }

    const auto &criteria = options.convergence;
    const bool finite_tolerances =
        std::isfinite(criteria.barrier_rtol) && std::isfinite(criteria.barrier_atol)
        && std::isfinite(criteria.path_rtol) && std::isfinite(criteria.path_atol);
    if (!finite_tolerances
        || criteria.barrier_rtol < 0 || criteria.barrier_atol < 0
        || criteria.path_rtol < 0 || criteria.path_atol < 0
        || (criteria.barrier_rtol == 0 && criteria.barrier_atol == 0)
        || (criteria.path_rtol == 0 && criteria.path_atol == 0)) {
        throw OptionsError(
            "Convergence tolerances must be finite and non-negative, with a "
            "nonzero barrier and path tolerance.");
    }
    if (criteria.min_iterations < 1 || criteria.patience < 1
        || criteria.min_iterations + criteria.patience - 1 > options.max_iterations) {
        throw OptionsError(
            "Convergence min-iterations and patience must be positive and reachable "
            "within the iteration limit.");
    }
    if (options.fixed_endpoints && options.frames_in < 3) {
        throw OptionsError(
            "Convergence with fixed endpoints requires at least three frames.");
    }
    if (options.convergence_report.empty()) {
        throw OptionsError("--convergence requires --convergence-report.");
    }
}
