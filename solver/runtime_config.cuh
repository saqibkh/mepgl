#ifndef MEPGL_RUNTIME_CONFIG_CUH
#define MEPGL_RUNTIME_CONFIG_CUH

#include "real.cuh"

// Host-side copies used for allocation and launch geometry.
extern int mepgl_runtime_N;
extern real mepgl_runtime_dx;
extern bool mepgl_runtime_multicomponent;
extern bool mepgl_runtime_thin_film;

// Set the host values and copy the kernel values to CUDA constant memory.
void configureRuntime(int N, real dx, bool multicomponent, bool thin_film);

inline int runtimeBlockSize()
{
    return 512;
}

inline int runtimeGridSize()
{
    return (mepgl_runtime_N * mepgl_runtime_N) / runtimeBlockSize() + 1;
}

// Kernel code reads the values from constant memory. Host code uses ordinary
// globals. Keeping the established names limits this refactor to configuration
// plumbing and leaves the numerical expressions unchanged.
#if defined(__CUDA_ARCH__) && defined(MEPGL_DEVICE_RUNTIME_CONFIG)
#define N mepgl_device_N
#define dx mepgl_device_dx
#define MULTICOMPONENT mepgl_device_multicomponent
#define THIN_FILM mepgl_device_thin_film
#else
#define N mepgl_runtime_N
#define dx mepgl_runtime_dx
#define MULTICOMPONENT mepgl_runtime_multicomponent
#define THIN_FILM mepgl_runtime_thin_film
#endif

#define blockSizeX runtimeBlockSize()
#define gridSizeX runtimeGridSize()

#endif
