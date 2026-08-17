#ifndef MEPGL_OPTIONS_HPP
#define MEPGL_OPTIONS_HPP

#include <stdexcept>
#include <string>

#include "convergence.hpp"

struct SolverOptions {
    std::string simulation_name;
    char mode = '\0';
    int frames_in = 0;
    int frames_out = 0;
    int max_iterations = 0;
    int relaxation_steps = 25;
    int device_number = 0;
    bool multicomponent = false;
    bool thin_film = false;
    bool double_precision = false;
    bool fixed_endpoints = false;
    ConvergenceCriteria convergence;
    std::string convergence_report;
};

class OptionsError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

SolverOptions parseSolverOptions(int argc, const char *argv[]);
void validateSolverOptions(const SolverOptions &options, bool compiled_double_precision);

#endif
