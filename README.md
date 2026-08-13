# MEPGL

[![Test](https://github.com/maiani/mepgl/actions/workflows/test.yml/badge.svg)](https://github.com/maiani/mepgl/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Gauged string method for the computation of minimum energy paths (MEP) in Ginzburg-Landau (GL) models for superconductors and superfluids.

<img src="cover.gif" width="100%" />

This code is able to compute minimum energy paths of system described by the free energy

<img src="https://render.githubusercontent.com/render/math?math=F[\mathbf{A}, \psi_1, \psi_2] = \sum_{\alpha=1,2} [ \sum_{k=x,y} \frac{|D_{k} \psi_\alpha|^2}{2 m_{\alpha,kk}} %2B \frac{b_\alpha}{2} ( \frac{a_\alpha}{b_\alpha} %2B |\psi_\alpha|^2)^2] %2B \frac{1}{2}(\nabla \times \mathbf{A} - \mathbf{H})^2 %2B V_{\mathrm{int}}(\psi_1, \psi_2)\,.">

It is possible to simulate any 2D geometry with an arbitrary initial guess. Both single component system, i.e conventional superconductors, and unconventional multicomponent systems can be simulated. This includes anisotropic materials and systems featuring condensates with different charges. 

Linear Josephson coupling, density coupling and biquadratic Josephson coupling are implemented in the direct interaction term:

<img src="https://render.githubusercontent.com/render/math?math=V_{\mathrm{int}}(\psi_1, \psi_2) = \frac{\eta}{2}(\psi_1 \psi_2^* %2B \mathrm{c.c.}) %2B \frac{\gamma}{2} |\psi_1|^2 |\psi_2|^2 %2B \frac{\delta}{4} ([ \psi_1 \psi_2^* ]^2 %2B \mathrm{c.c.})\,.">

The code can also simulate thin films, where demagnetizing fields are ignored.

## Installation

### From a published Conda package

Once a release has been published to the `mepgl` channel on
[prefix.dev](https://prefix.dev/andmai/mepgl):

Install into an existing environment:

```
conda install -c https://prefix.dev/andmai/mepgl -c conda-forge mepgl
```

With [Pixi](https://pixi.sh), as a global tool:

```
pixi global install -c https://prefix.dev/andmai/mepgl -c conda-forge mepgl
```

Any of these installs the `mepgl` command together with a matching
`mepgl-solver-f32`/`mepgl-solver-f64` and the CUDA runtime dependencies,
without compiling anything locally. It still requires a Linux x86-64 host with
an NVIDIA GPU and a driver reporting CUDA 12.0 or newer.

### From source

#### Prerequisites

MEPGL currently supports Linux systems with an NVIDIA GPU and compatible
driver. Clone the repository, install [Pixi](https://pixi.sh), then create the
locked development and runtime environment with:

```
git clone https://github.com/maiani/mepgl.git
cd mepgl
pixi install
```

Pixi provides Python, a CUDA 12.x compiler and runtime libraries (12.8 in the
locked environment), CMake, Boost, Zlib, and the scientific Python
dependencies. The NVIDIA driver remains a host-system dependency. The
deliberately narrow platform and solver scope for
the first v3 package is recorded in [AGENTS.md](AGENTS.md).

#### Build the solver

Build the CUDA solver once before running simulations. Every build produces
two executables, `mepgl-solver-f32` (single precision) and `mepgl-solver-f64`
(double precision); the Python launcher picks the one matching a
configuration's `double_precision` setting automatically. 
```
pixi run build
```

For another GPU, invoke the build script inside the environment and supply its
compute capability, for example:

```
pixi run -e default bash solver/build.sh --cuda-architectures 75
```

Without `--cuda-architectures`, the build script produces a multi-architecture
fat binary instead: real code for compute capabilities 7.5, 8.0, 8.6, 8.9, and
9.0, plus PTX fallback compiled from 7.5 for newer architectures. This is what
the Conda package ships. `solver/build.sh --debug` produces a CUDA debug build.

Precision is the only physics property fixed by which executable you invoke.
Component count (single- or multi-condensate) and thin-film/magnetic-self-field
selection are runtime choices: every build accepts `--multicomponent` and
`--thin-film`, and the Python launcher passes them automatically from
`config.py`. Grid size, grid spacing, relaxation steps, and CUDA device
selection are also runtime parameters and never require recompilation.

Inspect a compiled solver's contract without initializing CUDA:

```
solver/mepgl-solver-f32 --version
solver/mepgl-solver-f32 --build-info
```

The latter reports JSON containing the version, precision, and compiled CUDA
architectures — the properties fixed at build time. The Python launcher checks
these values before starting a simulation. CMake packages install both
solvers into the selected executable directory, for example:

```
pixi run cmake --install solver/build/cmake/release --prefix /target/prefix
```

## Usage

### Write a configuration

A configuration file provides the physical parameters and builds the initial
path. The default configuration is `examples/default.py`, with additional
configurations in the `examples` directory.

### Run the program

Run the default configuration with the installed command:

```
mepgl run examples/default.py
```

The command selects the `mepgl-solver-f32` or `mepgl-solver-f64` executable
from the active environment based on the configuration's `double_precision`
setting, and does not compile on each run. An alternate solver can be supplied
explicitly:

```
mepgl run examples/default.py --solver /path/to/mepgl-solver-f32
```

The single-component example is a reduced-size reproduction of the straight-
edge entry path in Fig. 1 of Benfenati et al. (2020): `kappa = 2`,
`H = 0.6 H_c`, a Meissner initial state, and a centered one-vortex final state.
It uses the same solver executable as any other configuration, since component
count is a runtime choice:

```
pixi run mepgl run examples/single_component.py --solver solver/mepgl-solver-f32
```

Simulation output is written under `./simulations` by default. Use `--workdir`
to select another working directory, and process an existing simulation with:

```
mepgl run examples/default.py --workdir /path/to/project
mepgl post simulation-name --workdir /path/to/project
```

During source development, `pixi run run` invokes the same entry point from the
editable Pixi environment with `examples/default.py` and the locally built
solver. The `MEPGL_SOLVER` environment variable is also supported.

If you want to skip the generation of the initial guess: `mepgl run CONFIG --no-init` or `mepgl run CONFIG -ni`.
If you want to reload the output of the simulation and continue the optimization: `mepgl run CONFIG --reload-continue` or `mepgl run CONFIG -rc`.

Runtime commands (press the key and then Enter):
- `+` and `-` change the number of relaxation steps.
- `q` stops the simulation and saves the results.
- `C` switch on and off NLCG.

The results of the simulation can be found in the `./simulations` folder under a directory with the name of the simulation.

Use `mepgl run CONFIG --reload-continue` to copy a simulation's previous
output back to its input and continue the optimization.

During source development, `python tools/rtanim.py` provides the legacy
real-time energy plot.

## Repository layout

- `src/mepgl/` contains the installable Python package and CLI.
- `solver/` contains the CUDA/C++ solver and CMake build.
- `examples/` contains simulation configurations.
- `tests/` contains Python and GPU qualification tests.
- `tools/` contains repository-only parameter, data-editing, and visualization
  utilities.

## Checks

```
pixi run check
pixi run gpu-check
```

`check` compiles the Python sources and CUDA solver. `gpu-check` additionally
runs, post-processes, and validates a deterministic 17×17, three-frame
simulation. The latter requires access to an NVIDIA GPU.

`tools/verify_runtime_physics_dispatch.py` is a one-time regression check for
the runtime physics-dispatch refactor: it builds the pre-refactor, per-variant
solver from git history alongside the current `mepgl-solver-f32`, runs the
smoke case through both across all four multicomponent x thin-film
combinations, and compares saved output numerically. Run it with
`pixi run python tools/verify_runtime_physics_dispatch.py` on a machine with a
working GPU.

Distribution artifacts are built with:

```
pixi run python-package
pixi run conda-package
```

`python-package` writes the Python-only wheel and source archive under
`build/packages`. `conda-package` writes the complete `linux-64` package,
including the single- and double-precision CUDA solver executables built as
multi-architecture binaries covering compute capabilities 7.5 through 9.0,
under `build/conda`. It builds locally and does not upload anything.

`pixi run release-check` runs the source checks and rebuilds both distribution
formats. GPU qualification remains a separate `pixi run gpu-check` gate so it
can be run on the supported hardware after installing the release candidate.

## References
This code has been used for the following papers:

* \[1\] Benfenati A., Maiani A., Rybakov F. N., Bababev E. - *Vortex nucleation barrier revisited* - https://arxiv.org/abs/1911.09513
* \[2\] Maiani A., Benfenati A., Bababev E. - *Vortex nucleation barriers and stable fractional vortices near boundaries in multicomponent superconductors* - https://arxiv.org/abs/2111.01061

If you use this code, please cite the repository and the methods described in 
```
@article{Benfenati_PRB_2020,
author = {Benfenati, Andrea and Maiani, Andrea and Rybakov, Filipp N. and Babaev, Egor},
doi = {10.1103/PhysRevB.101.220505},
issn = {24699969},
journal = {Physical Review B},
month = {jun},
number = {22},
pages = {220505},
title = {{Vortex nucleation barrier in superconductors beyond the Bean-Livingston approximation: A numerical approach for the sphaleron problem in a gauge theory}},
url = {http://arxiv.org/abs/1911.09513 https://link.aps.org/doi/10.1103/PhysRevB.101.220505},
volume = {101},
year = {2020}
}
```
and, for the multicomponent version, in 
```
@article{Maiani_PRB_2022, 
year = {2022}, 
title = {{Vortex nucleation barriers and stable fractional vortices near boundaries in multicomponent superconductors}}, 
author = {Maiani, Andrea and Benfenati, Andrea and Babaev, Egor}, 
journal = {Physical Review B}, 
issn = {2469-9950}, 
doi = {10.1103/PhysRevB.105.224507}, 
pages = {224507}, 
number = {22}, 
volume = {105}, 
}
```

## Built With

* [cnpy](https://github.com/rogersce/cnpy) - Library used to save the data in Numpy format

## Authors

* **Andrea Maiani** <research@andreamaiani.com> - [maiani](https://github.com/maiani)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details
