#!/usr/bin/env bash

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build_type=Release
precision=OFF
multicomponent=ON
thin_film=OFF
cuda_architectures=

while (($#)); do
    case "$1" in
        -d | --debug) build_type=Debug ;;
        --double-precision) precision=ON ;;
        --single-component) multicomponent=OFF ;;
        --thin-film) thin_film=ON ;;
        --cuda-architectures)
            shift
            cuda_architectures=${1:?--cuda-architectures requires a value}
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
    shift
done

cuda_compiler=$(command -v nvcc || true)
if [[ -z "$cuda_compiler" ]]; then
    echo "nvcc was not found. Run this command inside the Pixi environment." >&2
    exit 1
fi

build_dir="$script_dir/build/cmake/${build_type,,}"
cmake_args=(
    -S "$script_dir/src"
    -B "$build_dir"
    -G Ninja
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    -DCMAKE_BUILD_TYPE="$build_type"
    -DCMAKE_CUDA_COMPILER="$cuda_compiler"
    -DMEPGL_DOUBLE_PRECISION="$precision"
    -DMEPGL_MULTICOMPONENT="$multicomponent"
    -DMEPGL_THIN_FILM="$thin_film"
)

if [[ -n "$cuda_architectures" ]]; then
    cmake_args+=("-DCMAKE_CUDA_ARCHITECTURES=$cuda_architectures")
fi

echo "==> Building $build_type MEPGL solver."
cmake "${cmake_args[@]}"
cmake --build "$build_dir" --parallel
cp -f "$build_dir/mepgl-solver" "$script_dir/mepgl-solver"
