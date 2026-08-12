#!/usr/bin/env bash

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build_type=Release
multicomponent=ON
thin_film=OFF
# Provisional multi-architecture fat-binary target: real code for sm_75,
# sm_80, sm_86, sm_89, and sm_90, plus PTX fallback from sm_75 (the oldest
# selected architecture). Override with --cuda-architectures for a faster,
# single-architecture development build.
cuda_architectures="75;80-real;86-real;89-real;90-real"

while (($#)); do
    case "$1" in
        -d | --debug) build_type=Debug ;;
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
    -S "$script_dir"
    -B "$build_dir"
    -G Ninja
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    -DCMAKE_BUILD_TYPE="$build_type"
    -DCMAKE_CUDA_COMPILER="$cuda_compiler"
    -DMEPGL_MULTICOMPONENT="$multicomponent"
    -DMEPGL_THIN_FILM="$thin_film"
)

if [[ -n "$cuda_architectures" ]]; then
    cmake_args+=("-DCMAKE_CUDA_ARCHITECTURES=$cuda_architectures")
fi

echo "==> Building $build_type MEPGL solver (single- and double-precision)."
cmake "${cmake_args[@]}"
cmake --build "$build_dir" --parallel
cp -f "$build_dir/mepgl-solver-f32" "$script_dir/mepgl-solver-f32"
cp -f "$build_dir/mepgl-solver-f64" "$script_dir/mepgl-solver-f64"
