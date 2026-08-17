#ifndef MEPGL_RUNTIME_CONFIG_CUH
#define MEPGL_RUNTIME_CONFIG_CUH

#include "real.cuh"

struct RuntimeConfig {
    int nx;
    int ny;
    real dx;
    real dy;
    bool multicomponent;
    bool thin_film;
};

extern RuntimeConfig mepgl_runtime_config;
void configureRuntime(const RuntimeConfig &config);

inline int runtimeBlockSize()
{
    return 512;
}

inline int runtimeGridSize()
{
    return (mepgl_runtime_config.nx * mepgl_runtime_config.ny
            + runtimeBlockSize() - 1) / runtimeBlockSize();
}

#if defined(__CUDA_ARCH__) && defined(MEPGL_DEVICE_RUNTIME_CONFIG)
#define MEPGL_CONFIG mepgl_device_runtime_config
#else
#define MEPGL_CONFIG mepgl_runtime_config
#endif

#define Nx (MEPGL_CONFIG.nx)
#define Ny (MEPGL_CONFIG.ny)
#define Nxy (MEPGL_CONFIG.nx * MEPGL_CONFIG.ny)
#define dx (MEPGL_CONFIG.dx)
#define dy (MEPGL_CONFIG.dy)
#define MULTICOMPONENT (MEPGL_CONFIG.multicomponent)
#define THIN_FILM (MEPGL_CONFIG.thin_film)

#define blockSizeX runtimeBlockSize()
#define gridSizeX runtimeGridSize()

#endif
