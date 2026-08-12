# MEPGL

Gauged string method for the computation of minimum energy paths (MEP) in Ginzburg-Landau (GL) models for superconductors and superfluids.

<img src="cover.gif" width="100%" />

This code is able to compute minimum energy paths of system described by the free energy

<img src="https://render.githubusercontent.com/render/math?math=F[\mathbf{A}, \psi_1, \psi_2] = \sum_{\alpha=1,2} [ \sum_{k=x,y} \frac{|D_{k} \psi_\alpha|^2}{2 m_{\alpha,kk}} %2B \frac{b_\alpha}{2} ( \frac{a_\alpha}{b_\alpha} %2B |\psi_\alpha|^2)^2] %2B \frac{1}{2}(\nabla \times \mathbf{A} - \mathbf{H})^2 %2B V_{\mathrm{int}}(\psi_1, \psi_2)\,.">

It is possible to simulate any 2D geometry with an arbitrary initial guess. Both single component system, i.e conventional superconductors, and unconventional multicomponent systems can be simulated. This includes anisotropic materials and systems featuring condensates with different charges. 

Linear Josephson coupling, density coupling and biquadratic Josephson coupling are implemented in the direct interaction term:

<img src="https://render.githubusercontent.com/render/math?math=V_{\mathrm{int}}(\psi_1, \psi_2) = \frac{\eta}{2}(\psi_1 \psi_2^* %2B \mathrm{c.c.}) %2B \frac{\gamma}{2} |\psi_1|^2 |\psi_2|^2 %2B \frac{\delta}{4} ([ \psi_1 \psi_2^* ]^2 %2B \mathrm{c.c.})\,.">

The code can also simulate thin films, where demagnetizing fields are ignored.

## Getting Started

### Prerequisites

MEPGL currently supports Linux systems with an NVIDIA GPU and compatible
driver. Install [Pixi](https://pixi.sh), then create the locked development and
runtime environment with:

```
pixi install
```

Pixi provides Python, the CUDA 12.8 compiler and runtime libraries, CMake,
Boost, Zlib, and the scientific Python dependencies. The NVIDIA driver remains
a host-system dependency.

### Build the solver

Build the CUDA solver once before running simulations. The default Pixi task
targets compute capability 8.9, matching the development RTX 4060:

```
pixi run build
```

For another GPU, invoke the build script inside the environment and supply its
compute capability, for example:

```
pixi run -e default bash mepgl/compile.sh --cuda-architectures 75
```

The build produces `mepgl/mepgl-solver`. CMake also provides the following
build variants from the `mepgl` directory:

* `./compile.sh --double-precision` for double precision.
* `./compile.sh --single-component` for a single condensate.
* `./compile.sh --thin-film` to omit magnetic self-field terms.
* `./compile.sh --debug` for a CUDA debug build.

Options can be combined. Precision, component count, and thin-film support alter
the compiled equations, so they must match `config.py`. Grid size, grid spacing,
relaxation steps, and CUDA device selection are runtime parameters and do not
require recompilation.

### Write a configuration

A configuration file provides the physical parameters and builds the initial
path. `mepgl/config.py` remains the default, and examples are included in the
`examples` directory.

### Run the program

Run the default configuration with:

```
pixi run run
```

The `run` task uses the already-built solver and does not rebuild it. Pass
another configuration after `--`:

```
pixi run run -- ../examples/single_component.py
```

That example requires a matching build, for example:

```
pixi run -e default bash mepgl/compile.sh --single-component --cuda-architectures 89
pixi run run -- ../examples/single_component.py
```

The launcher uses `./mepgl-solver` by default. An installed or alternate solver
can be selected with `--solver /path/to/mepgl-solver` or the `MEPGL_SOLVER`
environment variable.

If you want to skip the generation of the initial guess: `./run.py --no-init` or `./run.py -ni` 
If you want to reload the output of the simulation and continue the optimization: `./run.py --reload-continue` or `./run.py -rc` 

Runtime commands (press the key and then Enter):
- `+` and `-` change the number of relaxation steps.
- `q` stops the simulation and saves the results.
- `C` switch on and off NLCG.

The results of the simulation can be found in the `./simulations` folder under a directory with the name of the simulation.

To run simulations in batches the `./batch_run.py` file can be used. You will need to edit it and the config file.

If you want to continue a simulation run `./reload.py` to load the output of the previous run as initial guess, 
then run the simulation with `./run.py --noinit` to prevent overwriting the input files.

You can check the mep in real-time while the simulation is running using `./rtanim.py`. 

### Checks

```
pixi run check
pixi run gpu-check
```

`check` compiles the Python sources and CUDA solver. `gpu-check` additionally
runs, post-processes, and validates a deterministic 17×17, three-frame
simulation. The latter requires access to an NVIDIA GPU. Distribution artifacts
can be built with `pixi run package`; `pixi run release-check` runs the CPU-side
checks and builds those artifacts together.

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

This project is licensed under the MIT License - see the [LICENSE.md](LICENSE.md) file for details
