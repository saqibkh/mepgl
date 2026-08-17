# Changelog

All notable changes to MEPGL are documented in this file.

## [3.1.0] - 2026-08-17

### Added

- Add optional per-stage convergence criteria based on energy-barrier stability
  and gauge-invariant path displacement, with minimum-iteration and patience
  controls, early stopping, strict failure at the configured cap, and an
  aggregated machine-readable `convergence.json` report.
- Support rectangular Cartesian grids with independent x/y dimensions and
  spacings. Solver build metadata advertises the capability.
- Add an optional `fixed_endpoints` simulation setting and native
  `--fixed-endpoints` flag that preserve the first and last path frames while
  relaxing the interior of the string. Solver build metadata advertises the
  capability so the frontend rejects an older incompatible native executable.

### Changed

- Rename the canonical configuration limit to `max_iterations` and the native
  option to `--max-iterations`; retain `iterations` as a compatibility alias
  and advertise the native capability in solver build metadata.
- Move native command-line parsing and validation into a host-only options
  module, separate from CUDA solver orchestration.
- Make Matplotlib, SciPy, and tqdm optional plotting dependencies and require
  an explicit `--plots` flag to generate figures during `run` or `post`.
- Standardize scalar spatial arrays as `(Ny, Nx)` and path fields as
  `(F, Ny, Nx)`, normalize legacy input orientation at the Python boundary,
  and derive native grid geometry directly from `x.npy` and `y.npy` instead of
  duplicating it in launcher arguments.
- Replace the NVIDIA CUDA Samples-derived error helper with a small,
  independently implemented wrapper around the public CUDA Runtime and
  cuSPARSE error-reporting APIs.
- Serialize the native convergence report with Boost.JSON instead of manual
  stream formatting, so numeric types and non-finite values are encoded
  correctly.
- Report a non-zero solver exit status as a concise error instead of a Python
  traceback.
- Select the cuSPARSE tridiagonal solver by element type, so cubic
  redistribution (`mode = "C"`) works in the double-precision solver. Previously
  it hard-coded the single-precision `cusparseSgtsv2`, and the whole cubic path
  was preprocessed out of the double-precision build: the stage then relaxed
  nothing at all, and because the fields never changed, both convergence
  residuals were exactly zero and the report certified the no-op as converged.
  Reject any mode outside `M`, `S`, `L`, `C` during option validation and fail
  instead of falling through the dispatch chain, so a mistyped mode can no longer
  produce the same silent no-op in either build.
- Include `cusparse.h` rather than the `cusparse_v2.h` compatibility alias.
- Enable convergence criteria in `examples/single_component_vortex_entry.py`
  (stops at iteration 29 of 200) and `examples/multistep.py` (44 of 165), whose
  barriers reproduce their fixed-iteration values to better than 0.05%. The
  remaining examples keep plain iteration limits and say why: their barriers are
  still descending, or stall on a plateau, where a residual-based criterion stops
  early.
- Replace the convergence tolerances documented in `README.md`, which were
  roughly a thousand times tighter than any run can achieve, and document the
  reparameterization limit cycle that sets the floor along with the metastability
  caveat.
- Write the live free-energy trace to
  `simulations/<simulation_name>/energy.csv` instead of a single `energy.csv` in
  the working directory that every simulation overwrote, and rename it into
  place so a reader never observes a partially written file. `tools/rtanim.py`
  now takes the simulation name and an optional `--workdir`.

## [3.0] - 2026-08-14

### Added

- Provide an installed Typer-based `mepgl` command with `run` and `post`
  subcommands that operate outside the source repository.
- Add CLI tests and an end-to-end deterministic GPU package qualification test.
- Add native solver version and machine-readable build metadata reporting.
- Add a rattler-build recipe for a complete `linux-64`, Python 3.12, CUDA 12.8,
  `sm_89` Conda package.
- Add a GitHub Actions workflow (`.github/workflows/test.yml`) that runs the
  Python compile-check and test suite via plain `pip install`, across Python
  3.11-3.14, on every push and pull request. It has no GPU and does not build
  the CUDA solver.
- Add a GitHub Actions workflow (`.github/workflows/publish.yml`) that builds,
  tests, and publishes the Conda package to `andmai/science` on prefix.dev when
  a `v*` tag is pushed or it is manually dispatched, authenticated with a
  `PREFIX_API_KEY` repository secret. Document the resulting install command
  (`conda`/`mamba`/`pixi` against `https://prefix.dev/andmai/science` plus
  `conda-forge`) in `README.md`.
- Add `examples/multistep.py` (a two-stage simulation: a Maxwell-only field
  warm-up followed by linear-spline path relaxation), `examples/thin_film.py`
  (`thin_film = True`, holding the vector potential fixed instead of relaxing
  it self-consistently), and `examples/multiple_vortices.py` (two vortices
  entering the same component from opposite edges).

### Changed

- Make CLI help tests insensitive to ANSI styling, expose pytest through the
  `dev` project extra, centralize pytest options, and let every Python version
  in the CI matrix finish.
- Update GitHub Actions to current releases and declare minimal token
  permissions for test and publishing workflows.
- Make the publishing workflow upload the exact locally built Conda
  artifact instead of rebuilding it during upload.
- Document isolated Pixi-project installation as the default way to try the
  published package instead of assuming a global installation.
- Align single- and multicomponent summary plots, restore full-domain
  pseudospin views, normalize pseudospin arrows, and use practical image DPI.
- Correct boundary winding numbers using wrapped phase increments and combine
  energy, integer winding, and flux in units of `Phi_0` into `path_summary.pdf`.
- Add `path_parameterization.pdf` to compare geometric and physical path
  coordinates against normalized frame index.
- Remove the obsolete standalone compact plotter in favor of the installed
  `mepgl post` workflow.
- Widen the Python and CUDA dependency pins in `pyproject.toml` and
  `recipe/recipe.yaml` from an exact minor version (`3.12.*`/`12.8.*`) to a
  range (Python `>=3.11`, CUDA `12.*`). Qualification is still performed with
  Python 3.12 and CUDA 12.8; this only widens what the package declares as
  installable.
- Make component count and thin-film/magnetic-self-field selection runtime
  flags (`--multicomponent`, `--thin-film`) accepted by every solver
  executable, instead of separate CMake-configured build variants. Only the
  multicomponent, magnetic-self-field combination remains qualified; the other
  runtime combinations are experimental.
- Build both `mepgl-solver-f32` (single precision) and `mepgl-solver-f64`
  (double precision) executables from every solver build, and make the
  Python launcher pick the one matching a configuration's `double_precision`
  setting automatically instead of requiring a single precision-specific
  build. `mepgl-solver-f64` remains an experimental, unqualified variant.
- Build the solver as a multi-architecture CUDA fat binary by default (real
  code for `sm_75`, `sm_80`, `sm_86`, `sm_89`, and `sm_90`, with PTX fallback
  from `sm_75`) instead of one executable per named GPU architecture; a
  single architecture can still be requested with `--cuda-architectures` for
  faster development builds.
- Separate solver compilation from simulation execution.
- Pass grid size, grid spacing, relaxation steps, and CUDA device selection to
  the prebuilt solver at runtime.
- Configure precision and CUDA architectures explicitly through CMake.
- Make the Python launcher reject an incompatible solver precision.
- Install the native solver through CMake using the platform executable
  directory and validate its version and compiled precision before a run.
- Generate NumPy input files with the precision selected by the simulation.
- Replace `environment.yml` with a locked Pixi environment and build, run,
  check, and GPU-validation tasks.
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
- Rename the ambiguous `examples/default.py` configuration to
  `examples/two_component_vortex_entry.py` and give its simulation output the
  matching descriptive name.
- Keep development solver executables only in CMake's build directory instead
  of copying duplicate binaries into `solver/` after every build.
- Consolidate the GPU smoke runner into `gpu-check` and avoid rebuilding the
  development solver during `release-check` when the Conda package already
  performs a clean native build and its recipe tests.
- Remove the redundant clean-prefix Conda validation script and `package-check`
  task; the package recipe already exercises its contents and installed tools.
- Remove the unused Numba runtime dependency after replacing the winding
  calculation with NumPy.
- Use `pyproject.toml` as the single source of the project version for Python,
  native solver, and Conda package builds.
- Validate cnpy ZIP metadata and zlib return codes at runtime, eliminating
  release-build warnings caused by checks that disappeared with assertions.
- Refresh the README around the packaged CLI and current examples, removing
  obsolete paths, duplicated instructions, and internal migration details.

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
