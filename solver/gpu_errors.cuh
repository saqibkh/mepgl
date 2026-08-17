#ifndef MEPGL_GPU_ERRORS_CUH
#define MEPGL_GPU_ERRORS_CUH

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>
#include <cusparse.h>

namespace mepgl {
namespace detail {

inline void check_gpu_status(cudaError_t status, const char *expression,
                             const char *file, int line) {
  if (status == cudaSuccess) {
    return;
  }

  std::fprintf(stderr,
               "CUDA error at %s:%d: %s returned %s (%d): %s\n",
               file, line, expression, cudaGetErrorName(status),
               static_cast<int>(status), cudaGetErrorString(status));
  std::exit(EXIT_FAILURE);
}

inline void check_gpu_status(cusparseStatus_t status, const char *expression,
                             const char *file, int line) {
  if (status == CUSPARSE_STATUS_SUCCESS) {
    return;
  }

  std::fprintf(stderr,
               "cuSPARSE error at %s:%d: %s returned %s (%d): %s\n",
               file, line, expression, cusparseGetErrorName(status),
               static_cast<int>(status), cusparseGetErrorString(status));
  std::exit(EXIT_FAILURE);
}

}  // namespace detail
}  // namespace mepgl

#define MEPGL_GPU_CHECK(expression)                                         \
  ::mepgl::detail::check_gpu_status((expression), #expression, __FILE__,   \
                                    __LINE__)

#endif  // MEPGL_GPU_ERRORS_CUH
