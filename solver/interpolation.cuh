#ifndef INTERPOLATION_CUH
#define INTERPOLATION_CUH

#include <cusparse_v2.h>

__host__
void arcLength(int point_count, int F, real*s, real2 *dev_a, real2 *dev_psi_1, real2 *dev_psi_2, bool multicomponent);

__host__
void arcLengthJB(int point_count, int F, real*s_jb, real*b, real2 *j_1, real2 *j_2, bool multicomponent);

__host__
void arcLengthAbsGrad(int point_count, int F, real*s_ag, real*dev_psi_1_abs, real2 *dev_cd_1,
                                                 real*dev_psi_2_abs, real2 *dev_cd_2, bool multicomponent);

__host__
void redistributeLinear(cusparseHandle_t handle, int point_count,
                        int F, real*s, real2 *dev_a, real2 *dev_psi_1, real2 *dev_psi_2,
                        int F_new, real2 *dev_a_new, real2 *dev_psi_1_new, real2 *dev_psi_2_new,
                        bool multicomponent);

__host__
void redistributeCubic(cusparseHandle_t handle, int point_count,
                        int F, real*s, real2 *dev_a, real2 *dev_psi_1, real2 *dev_psi_2,
                        int F_new, real2 *dev_a_new, real2 *dev_psi_1_new, real2 *dev_psi_2_new,
                        bool multicomponent);

#endif
