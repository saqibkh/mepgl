#include <cassert>
#include <string>

#include "options.hpp"

namespace {

SolverOptions parseCanonical()
{
    const char *arguments[] = {
        "mepgl-solver",
        "--simname", "test",
        "--mode", "L",
        "--Fin", "3",
        "--Fout", "5",
        "--max-iterations", "7",
    };
    return parseSolverOptions(11, arguments);
}

SolverOptions parseLegacy()
{
    const char *arguments[] = {
        "mepgl-solver",
        "--simname", "test",
        "--mode", "L",
        "--Fin", "3",
        "--Fout", "5",
        "--iterations", "7",
    };
    return parseSolverOptions(11, arguments);
}

}  // namespace

int main()
{
    const auto canonical = parseCanonical();
    assert(canonical.simulation_name == "test");
    assert(canonical.mode == 'L');
    assert(canonical.frames_in == 3);
    assert(canonical.frames_out == 5);
    assert(canonical.max_iterations == 7);
    validateSolverOptions(canonical, false);

    const auto legacy = parseLegacy();
    assert(legacy.max_iterations == 7);

    const char *ambiguous[] = {
        "mepgl-solver",
        "--simname", "test",
        "--mode", "L",
        "--Fin", "3",
        "--Fout", "5",
        "--max-iterations", "7",
        "--iterations", "8",
    };
    bool rejected = false;
    try {
        parseSolverOptions(13, ambiguous);
    } catch (const OptionsError &error) {
        rejected = std::string(error.what()).find("do not combine") != std::string::npos;
    }
    assert(rejected);

    // An unhandled mode relaxes nothing, and a zero residual looks converged to
    // the tracker, so validation has to reject it up front. Every documented
    // mode stays accepted in both precisions.
    for (const char mode : {'M', 'S', 'L', 'C'}) {
        SolverOptions accepted = canonical;
        accepted.mode = mode;
        validateSolverOptions(accepted, false);
        accepted.double_precision = true;
        validateSolverOptions(accepted, true);
    }

    for (const char mode : {'X', 'c', '\0'}) {
        SolverOptions invalid = canonical;
        invalid.mode = mode;
        bool mode_rejected = false;
        try {
            validateSolverOptions(invalid, false);
        } catch (const OptionsError &error) {
            mode_rejected =
                std::string(error.what()).find("M, S, L, or C") != std::string::npos;
        }
        assert(mode_rejected);
    }
}
