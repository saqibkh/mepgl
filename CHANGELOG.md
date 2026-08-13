# Changelog

All notable changes to MEPGL are documented in this file.

## [Unreleased]

This development line is intended for MEPGL 3.0.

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
- Add a GitHub Actions release workflow (`.github/workflows/release.yml`) that
  builds the wheel, source distribution, and Conda package on every `v*` tag
  push and attaches them to a draft GitHub Release, packaging the Conda build
  as an indexed channel directory (`mepgl-conda-channel-linux-64.zip`) rather
  than a bare `.conda` file, since installing directly from a bare file skips
  dependency resolution. It never publishes to PyPI or a Conda channel and
  never un-drafts the release. Installation instructions for this artifact are
  not yet documented in the README.
- Add a manually-dispatched GitHub Actions workflow
  (`.github/workflows/publish.yml`) that publishes the Conda package to a
  prefix.dev channel, authenticated with a `PREFIX_API_KEY` repository secret.
  It runs only on explicit `workflow_dispatch` against an operator-selected
  tag, never automatically. Document the resulting install command
  (`conda`/`mamba`/`pixi` against `https://prefix.dev/andmai/mepgl` plus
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
  permissions for test, release, and publishing workflows.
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
