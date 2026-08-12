# Changelog

All notable changes to MEPGL are documented in this file.

## [Unreleased]

This development line is intended for MEPGL 3.0.

### Added

- Provide an installed Typer-based `mepgl` command with `run` and `post`
  subcommands that operate outside the source repository.
- Define the initial packaged platform, CUDA, GPU, and solver-variant support
  contract in `AGENTS.md`.
- Add CLI tests and an end-to-end deterministic GPU package qualification test.
- Add native solver version and machine-readable build metadata reporting.
- Add a rattler-build recipe for a complete `linux-64`, Python 3.12, CUDA 12.8,
  `sm_89` Conda package.

### Changed

- Separate solver compilation from simulation execution.
- Pass grid size, grid spacing, relaxation steps, and CUDA device selection to
  the prebuilt solver at runtime.
- Configure precision, component count, thin-film equations, and CUDA
  architectures explicitly through CMake.
- Install the native executable as `mepgl-solver` and make the Python launcher
  reject incompatible solver variants.
- Install the native solver through CMake using the platform executable
  directory and validate its version and compiled physics variant before a run.
- Generate NumPy input files with the precision selected by the simulation.
- Replace `environment.yml` with a locked Pixi environment and build, run,
  check, and GPU-validation tasks.
- Make the release workflow build both the Python-only distributions and the
  complete Conda package.
- Rename the public Python import from `mepgl_lib` to `mepgl` and adopt a clear
  repository layout: `src/mepgl` for Python, `solver` for CUDA/C++, `examples`
  for configurations, `tests` for qualification, and `tools` for repository
  utilities.
- Move the standalone compact plotter and Ginzburg-Landau parameter calculator
  from the legacy `extra` directory into `tools`.
- Include native solver sources, examples, tests, tools, and release documents
  in the source distribution while keeping the wheel Python-only.
- Use a portable 512-thread solver launch size so register-heavy kernels run on
  current CUDA architectures.
- Turn the single-component example into a reduced-size reproduction of the
  published straight-edge vortex-entry path, with an explicit conversion from
  the paper's conventions to `kappa = 2` and `H = 0.6 H_c` in solver units.

### Removed

- Remove broken hard-coded batch and result-collection scripts, unused
  neighbor-map helpers, and an unreachable duplicate plotting implementation.

## [2.0] - 2026-08-12

This release records the established CUDA implementation at commit
`79ec8b7f06b21556b2a55b315f1cc97ccc8370cb`.

### Added

- Configurable single- and multicomponent Ginzburg-Landau simulations.
- Thin-film mode, configurable domains, initial-state builders, and vortex
  initialization.
- Linear and cubic string redistribution, nonlinear conjugate-gradient
  relaxation, real-time plotting, and post-processing utilities.
- Citation metadata and examples for scientific use.

### Changed

- Avoid recompilation when generated solver headers are unchanged.
- Improve launcher, plotting, builder, and parameter-helper workflows.

[Unreleased]: https://github.com/maiani/mepgl/compare/v2.0...HEAD
[2.0]: https://github.com/maiani/mepgl/releases/tag/v2.0
