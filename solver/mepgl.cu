/******************************************************
 * Simplified String method for Ginzburg Landau System 
 ******************************************************/

#include <future>
#include <thread>
#include <chrono>
#include <string>
#include <iostream>
#include <fstream>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <unistd.h>
#include <fcntl.h>

#include <cusparse.h>

#include "gpu_errors.cuh"

#include "real.cuh"
#include "parallel_sum.cuh"
#include "convergence.cuh"
#include "nlcg.cuh"
#include "interpolation.cuh"
#include "io.cuh"
#include "options.hpp"

#include "runtime_config.cuh"

// Choice of the metric. Option: s or s_jb
#define S s_jb

static cusparseHandle_t handle;

__host__
ConvergenceResult loop( bool &stop_flag, const std::string &simulation_name,
           unsigned int max_iterations, int &relaxation_steps, unsigned int F,
           int* dev_comp_nn_map, int* dev_sc_nn_map, 
           real* dev_a_1, real* dev_b_1, real* dev_m_xx_1, real* dev_m_yy_1,
           real* dev_a_2, real* dev_b_2, real* dev_m_xx_2, real* dev_m_yy_2,
           real* dev_h, real* dev_q_1, real* dev_q_2, real *dev_eta, real *dev_gamma, real *dev_delta,
           real2* &dev_a, real2* &dev_psi_1, real2* &dev_psi_2,
           real* dev_b, real2 *dev_j_1, real2 *dev_j_2,
           real* fenergy, real *s, real *s_jb,
           bool &nlcg, char &mode, bool multicomponent,
           bool fixed_endpoints, const ConvergenceCriteria &convergence){

    // Stuff for linesearch
    real4 *poly_coeff = nullptr;
    real *alpha = nullptr;
    MEPGL_GPU_CHECK(cudaMallocManaged(&poly_coeff, F*sizeof(real4)));
    MEPGL_GPU_CHECK(cudaMallocManaged(&alpha, F*sizeof(real)));

    // Norm squared of gradient
    real *g_norm2 = nullptr;
    real *g_norm2_old = nullptr;    
    real *g_delta_g = nullptr;    
    MEPGL_GPU_CHECK(cudaMallocManaged(&g_norm2, F*sizeof(real)));
    MEPGL_GPU_CHECK(cudaMallocManaged(&g_norm2_old, F*sizeof(real)));
    MEPGL_GPU_CHECK(cudaMallocManaged(&g_delta_g, F*sizeof(real)));
        
    // Buffer for interpolation
    real2 *dev_a_new = nullptr; 
    real2 *dev_psi_1_new = nullptr;
    real2 *dev_psi_2_new = nullptr;
    MEPGL_GPU_CHECK(cudaMalloc(&dev_a_new, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_psi_1_new, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_psi_2_new, F*Nxy*sizeof(real2)));

    // Gradient
    real2 *dev_a_g =  nullptr;
    real2 *dev_psi_1_g =  nullptr;
    real2 *dev_psi_2_g =  nullptr;
    MEPGL_GPU_CHECK(cudaMalloc(&dev_a_g, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_psi_1_g, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_psi_2_g, F*Nxy*sizeof(real2)));

    real2 *dev_a_g_old =  nullptr;
    real2 *dev_psi_1_g_old =  nullptr;
    real2 *dev_psi_2_g_old =  nullptr;
    MEPGL_GPU_CHECK(cudaMalloc(&dev_a_g_old, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_psi_1_g_old, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_psi_2_g_old, F*Nxy*sizeof(real2)));
    
    real2 *dev_a_d =  nullptr;
    real2 *dev_psi_1_d =  nullptr;
    real2 *dev_psi_2_d =  nullptr;
    MEPGL_GPU_CHECK(cudaMalloc(&dev_a_d, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_psi_1_d, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_psi_2_d, F*Nxy*sizeof(real2)));

    real *dev_g_norm2_density = nullptr;
    real *dev_g_delta_g_density = nullptr;
    MEPGL_GPU_CHECK(cudaMalloc(&dev_g_norm2_density,F*Nxy*sizeof(real)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_g_delta_g_density,F*Nxy*sizeof(real)));

    real4 *dev_poly_coeff_density = nullptr;
    real  *dev_fenergy_density = nullptr;    
    MEPGL_GPU_CHECK(cudaMalloc(&dev_poly_coeff_density, F*Nxy*sizeof(real4)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_fenergy_density, F*Nxy*sizeof(real)));

    real *dev_prime_norm2_buffer = nullptr;
    real *dev_g_dot_prime_buffer = nullptr;
    MEPGL_GPU_CHECK(cudaMalloc(&dev_prime_norm2_buffer, F*Nxy*sizeof(real)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_g_dot_prime_buffer, F*Nxy*sizeof(real)));

    real *prime_norm2 = nullptr;
    real *g_dot_prime = nullptr;
    MEPGL_GPU_CHECK(cudaMallocManaged(&prime_norm2, F*sizeof(real)));
    MEPGL_GPU_CHECK(cudaMallocManaged(&g_dot_prime, F*sizeof(real)));

    /****************************** INITIALIZATION *********************************/

    // Initialize to zero gradient and direction
    MEPGL_GPU_CHECK(cudaMemset(dev_a_g, 0, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMemset(dev_psi_1_g, 0, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMemset(dev_psi_2_g, 0, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMemset(dev_a_g_old, 0, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMemset(dev_psi_1_g_old, 0, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMemset(dev_psi_2_g_old, 0, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMemset(dev_a_d, 0, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMemset(dev_psi_1_d, 0, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMemset(dev_psi_2_d, 0, F*Nxy*sizeof(real2)));

    // real *fenergy_at_step = new real[F*iterations];
    // real *g_norm2_at_step = new real[F*iterations];    
    
    real *fenergy_old = new real[F];

    for(int n = 0; n < F; n++){
        g_norm2[n] = INFINITY;
        g_norm2_old[n] = INFINITY;
        fenergy_old[n] = fenergy[n];
    }

    ConvergenceResult convergence_result;
    ConvergenceWorkspace convergence_workspace;
    std::unique_ptr<ConvergenceTracker> convergence_tracker;
    if (convergence.enabled) {
        allocateConvergenceWorkspace(convergence_workspace, F, Nxy);
        initializeConvergenceWorkspace(
            convergence_workspace, F, Nxy, dev_psi_1, dev_psi_2,
            dev_b, dev_j_1, dev_j_2, multicomponent);
        convergence_tracker.reset(
            new ConvergenceTracker(convergence, pathBarrier(fenergy, F)));
    }

    for(int counter = 0; counter < max_iterations; counter ++){

        printf( "\n" );
        printf( "Iteration:   %d\n", counter + 1);
            
        if(mode=='S'){

            printf("=> Relaxation steps: ");             
            nlcgSteps(
                relaxation_steps, F,
                dev_comp_nn_map, dev_sc_nn_map, 
                dev_a_1, dev_b_1, dev_m_xx_1, dev_m_yy_1, 
                dev_a_2, dev_b_2, dev_m_xx_2, dev_m_yy_2, 
                dev_h, dev_q_1, dev_q_2, dev_eta, dev_gamma, dev_delta,
                dev_a, dev_psi_1, dev_psi_2, 
                dev_a_g, dev_psi_1_g, dev_psi_2_g, 
                dev_a_g_old, dev_psi_1_g_old, dev_psi_2_g_old, 
                dev_a_d, dev_psi_1_d, dev_psi_2_d,
                dev_g_norm2_density, dev_g_delta_g_density,
                g_norm2, g_norm2_old, g_delta_g, alpha,
                dev_fenergy_density, dev_poly_coeff_density, fenergy, poly_coeff,
                nlcg, false, fixed_endpoints
                );
        } else if(mode=='M'){

            printf("=> Relaxation steps: ");
            nlcgSteps(
                relaxation_steps, F,
                dev_comp_nn_map, dev_sc_nn_map, 
                dev_a_1, dev_b_1, dev_m_xx_1, dev_m_yy_1, 
                dev_a_2, dev_b_2, dev_m_xx_2, dev_m_yy_2, 
                dev_h, dev_q_1, dev_q_2, dev_eta, dev_gamma, dev_delta,
                dev_a, dev_psi_1, dev_psi_2, 
                dev_a_g, dev_psi_1_g, dev_psi_2_g, 
                dev_a_g_old, dev_psi_1_g_old, dev_psi_2_g_old, 
                dev_a_d, dev_psi_1_d, dev_psi_2_d,
                dev_g_norm2_density, dev_g_delta_g_density,
                g_norm2, g_norm2_old, g_delta_g, alpha,
                dev_fenergy_density, dev_poly_coeff_density, fenergy, poly_coeff,
                nlcg, true, fixed_endpoints
                );
        } else if(mode=='L'){


            printf("=> Linear interpolation step \n");
            arcLength(Nxy, F, s, dev_a, dev_psi_1, dev_psi_2, multicomponent);

            computeJB(F, dev_comp_nn_map, dev_sc_nn_map,
                dev_a_1, dev_b_1, dev_m_xx_1, dev_m_yy_1, 
                dev_a_2, dev_b_2, dev_m_xx_2, dev_m_yy_2, 
                dev_h, dev_q_1, dev_q_2,
                dev_a, dev_psi_1, dev_psi_2,
                dev_b, dev_j_1, dev_j_2);
            arcLengthJB(Nxy, F, s_jb, dev_b, dev_j_1, dev_j_2, multicomponent);

            // computeAbsGrad(F, dev_sc_nn_map,
            //                dev_q_1, dev_q_2,
            //                dev_a, dev_psi_1, dev_psi_2,
            //                dev_psi_abs_1, dev_cd_1,
            //                dev_psi_abs_2, dev_cd_2);
            // arcLengthAbsGrad(Nxy, F, s_jb, dev_psi_abs_1, dev_cd_1,
            //                              dev_psi_abs_1, dev_cd_2);

            redistributeLinear(handle, Nxy, F, S, dev_a, dev_psi_1, dev_psi_2,
                                         F, dev_a_new, dev_psi_1_new, dev_psi_2_new, multicomponent);
    
            // MEPGL_GPU_CHECK(cudaMemcpy(dev_a_new, dev_a, F*Nxy*sizeof(real2), cudaMemcpyDeviceToDevice));
            // MEPGL_GPU_CHECK(cudaMemcpy(dev_psi_1_new, dev_psi_1, F*Nxy*sizeof(real2), cudaMemcpyDeviceToDevice));
            // MEPGL_GPU_CHECK(cudaMemcpy(dev_psi_2_new, dev_psi_2, F*Nxy*sizeof(real2), cudaMemcpyDeviceToDevice));

            real2* temp_a = dev_a;
            dev_a = dev_a_new;
            dev_a_new = temp_a;
    
            real2* temp_psi_1 = dev_psi_1;
            dev_psi_1 = dev_psi_1_new;
            dev_psi_1_new = temp_psi_1;
    
            real2* temp_psi_2 = dev_psi_2;
            dev_psi_2 = dev_psi_2_new;
            dev_psi_2_new = temp_psi_2;

            printf("=> Relaxation steps: ");
            for(int n = 1; n < F-1; n++){
                g_norm2[n] = INFINITY;
                g_norm2_old[n] = INFINITY;
            }

            nlcgSteps(
                relaxation_steps, F,
                dev_comp_nn_map, dev_sc_nn_map, 
                dev_a_1, dev_b_1, dev_m_xx_1, dev_m_yy_1, 
                dev_a_2, dev_b_2, dev_m_xx_2, dev_m_yy_2, 
                dev_h, dev_q_1, dev_q_2, dev_eta, dev_gamma, dev_delta,
                dev_a, dev_psi_1, dev_psi_2, 
                dev_a_g, dev_psi_1_g, dev_psi_2_g, 
                dev_a_g_old, dev_psi_1_g_old, dev_psi_2_g_old, 
                dev_a_d, dev_psi_1_d, dev_psi_2_d,
                dev_g_norm2_density, dev_g_delta_g_density,
                g_norm2, g_norm2_old, g_delta_g, alpha,
                dev_fenergy_density, dev_poly_coeff_density, fenergy, poly_coeff,
                nlcg, false, fixed_endpoints
                );


        } else if(mode=='C'){

            printf("=> Cubic interpolation step \n");
            arcLength(Nxy, F, s, dev_a, dev_psi_1, dev_psi_2, multicomponent);
            computeJB(F, dev_comp_nn_map, dev_sc_nn_map,
                dev_a_1, dev_b_1, dev_m_xx_1, dev_m_yy_1,
                dev_a_2, dev_b_2, dev_m_xx_2, dev_m_yy_2,
                dev_h, dev_q_1, dev_q_2,
                dev_a, dev_psi_1, dev_psi_2,
                dev_b, dev_j_1, dev_j_2);
            arcLengthJB(Nxy, F, s_jb, dev_b, dev_j_1, dev_j_2, multicomponent);
            redistributeCubic(handle, Nxy, F, S, dev_a, dev_psi_1, dev_psi_2,
                                                F, dev_a_new, dev_psi_1_new, dev_psi_2_new, multicomponent);
    
            real2* temp_a = dev_a;
            dev_a = dev_a_new;
            dev_a_new = temp_a;
    
            real2* temp_psi_1 = dev_psi_1;
            dev_psi_1 = dev_psi_1_new;
            dev_psi_1_new = temp_psi_1;
    
            real2* temp_psi_2 = dev_psi_2;
            dev_psi_2 = dev_psi_2_new;
            dev_psi_2_new = temp_psi_2;

            for(int n = 1; n < F-1; n++){
                g_norm2[n] = INFINITY;
                g_norm2_old[n] = INFINITY;
            }

            nlcgSteps(
                relaxation_steps, F,
                dev_comp_nn_map, dev_sc_nn_map, 
                dev_a_1, dev_b_1, dev_m_xx_1, dev_m_yy_1, 
                dev_a_2, dev_b_2, dev_m_xx_2, dev_m_yy_2, 
                dev_h, dev_q_1, dev_q_2, dev_eta, dev_gamma, dev_delta,
                dev_a, dev_psi_1, dev_psi_2, 
                dev_a_g, dev_psi_1_g, dev_psi_2_g, 
                dev_a_g_old, dev_psi_1_g_old, dev_psi_2_g_old, 
                dev_a_d, dev_psi_1_d, dev_psi_2_d,
                dev_g_norm2_density, dev_g_delta_g_density,
                g_norm2, g_norm2_old, g_delta_g, alpha,
                dev_fenergy_density, dev_poly_coeff_density, fenergy, poly_coeff,
                nlcg, false, fixed_endpoints
                );

        } else {

            // Never fall through silently: an unhandled mode would leave the
            // fields untouched, which the convergence tracker reads as a zero
            // residual and certifies as converged.
            fprintf(stderr, "Unknown mode '%c'; expected one of M, S, L, C.\n", mode);
            std::exit(2);
        }
                

        /**************************** CONVERGENCE *************************/

        bool iteration_converged = false;
        if (convergence.enabled) {
            computeFreeEnergy(F,
                dev_comp_nn_map, dev_sc_nn_map,
                dev_a_1, dev_b_1, dev_m_xx_1, dev_m_yy_1,
                dev_a_2, dev_b_2, dev_m_xx_2, dev_m_yy_2,
                dev_h, dev_q_1, dev_q_2, dev_eta, dev_gamma, dev_delta,
                dev_a, dev_psi_1, dev_psi_2, fenergy);
            computeJB(F, dev_comp_nn_map, dev_sc_nn_map,
                dev_a_1, dev_b_1, dev_m_xx_1, dev_m_yy_1,
                dev_a_2, dev_b_2, dev_m_xx_2, dev_m_yy_2,
                dev_h, dev_q_1, dev_q_2,
                dev_a, dev_psi_1, dev_psi_2, dev_b, dev_j_1, dev_j_2);
            arcLengthJB(Nxy, F, s_jb, dev_b, dev_j_1, dev_j_2, multicomponent);
            const PathMetrics path_metrics = measurePathChange(
                convergence_workspace, F, Nxy, dev_psi_1, dev_psi_2,
                dev_b, dev_j_1, dev_j_2, multicomponent, fixed_endpoints);
            const ConvergenceSample sample = convergence_tracker->update(
                counter + 1, pathBarrier(fenergy, F), path_metrics);
            convergence_result.history.push_back(sample);
            iteration_converged = sample.converged;
        }

        /**************************** PRINTING AND SAVING *****************/

        // Computing mean norm
        real g_norm_mean = 0;

        for(int n = 0; n<F; n++){
            g_norm_mean += sqrt(g_norm2[n]);
        } 

        g_norm_mean = g_norm_mean/(F*Nxy);
        
        // computeFreeEnergy(F,
        //     dev_comp_nn_map, dev_sc_nn_map, 
        //     dev_a_1, dev_b_1, dev_m_xx_1, dev_m_yy_1, 
        //     dev_a_2, dev_b_2, dev_m_xx_2, dev_m_yy_2, 
        //     dev_h, dev_q_1, dev_q_2, dev_eta,
        //     dev_a, dev_psi_1, dev_psi_2, fenergy);
        
        // Print stuff
        printf("\n");
        printf("┌──────┬──────┬─────────────────┬─────────────────┬────────────────┬────────────────┐\n");
        printf("│ Sys# │   s  │  Free Energy    │  Delta Energy   │      ||g||     │      alpha     │\n");        
        printf("├──────┼──────┼─────────────────┼─────────────────┼────────────────┼────────────────┤\n");
        for(int n = 0; n<F; n+=max((F-1)/10,1)) 
            printf("│  %3.3d │ %4.2f │ %+.8e │ %+.8e │ %.8e │ %.8e │\n", n, s_jb[n], fenergy[n], fenergy[n]-fenergy_old[n],sqrt(g_norm2[n])/(Nxy), alpha[n]);
        printf("└──────┴──────┴─────────────────┴─────────────────┴────────────────┴────────────────┘\n");
        
        printf("\n");
        printf("||g||_mean      %e       \n", g_norm_mean);
        printf("\n");
        
        // Save stats
        for(int n = 0; n<F; n++){
            fenergy_old[n] = fenergy[n];
        }

        // Save stats
        // for(int n = 0; n<F; n++){
        //     g_norm2_at_step[counter+n*iterations] = g_norm2[n];
        //     fenergy_at_step[counter+n*iterations] = fenergy[n];
        // }
        
        saveEnergyTrace(simulation_name, fenergy, F);

        convergence_result.iterations_completed = counter + 1;
        if(stop_flag){
            convergence_result.termination_reason = "user_stop";
            break;
        }
        if(iteration_converged){
            convergence_result.converged = true;
            convergence_result.termination_reason = "converged";
            printf("Convergence criteria satisfied.\n");
            break;
        }
        if(counter + 1 == max_iterations){
            convergence_result.termination_reason =
                convergence.enabled ? "iteration_limit" : "disabled";
        }
    }

    if (convergence.enabled) {
        freeConvergenceWorkspace(convergence_workspace);
    }

    MEPGL_GPU_CHECK(cudaFree(dev_a_new));
    MEPGL_GPU_CHECK(cudaFree(dev_psi_1_new));
    MEPGL_GPU_CHECK(cudaFree(dev_psi_2_new));

    MEPGL_GPU_CHECK(cudaFree(dev_a_g));
    MEPGL_GPU_CHECK(cudaFree(dev_psi_1_g));
    MEPGL_GPU_CHECK(cudaFree(dev_psi_2_g));

    MEPGL_GPU_CHECK(cudaFree(dev_a_g_old));
    MEPGL_GPU_CHECK(cudaFree(dev_psi_1_g_old));
    MEPGL_GPU_CHECK(cudaFree(dev_psi_2_g_old));
    
    MEPGL_GPU_CHECK(cudaFree(dev_a_d));
    MEPGL_GPU_CHECK(cudaFree(dev_psi_1_d));
    MEPGL_GPU_CHECK(cudaFree(dev_psi_2_d));
    
    MEPGL_GPU_CHECK(cudaFree(dev_g_norm2_density));
    MEPGL_GPU_CHECK(cudaFree(dev_g_delta_g_density));

    MEPGL_GPU_CHECK(cudaFree(dev_poly_coeff_density));
    MEPGL_GPU_CHECK(cudaFree(dev_fenergy_density));
    
    MEPGL_GPU_CHECK(cudaFree(g_norm2));
    MEPGL_GPU_CHECK(cudaFree(g_norm2_old));
    MEPGL_GPU_CHECK(cudaFree(poly_coeff));
    MEPGL_GPU_CHECK(cudaFree(alpha));
    delete[] fenergy_old;
    
    // delete[] fenergy_at_step;
    // delete[] g_norm2_at_step;
    return convergence_result;
}


int main(int argc, const char *argv[]){
#ifdef MEPGL_DOUBLE_PRECISION
    constexpr bool compiled_double_precision = true;
#else
    constexpr bool compiled_double_precision = false;
#endif

    SolverOptions options;
    try {
        options = parseSolverOptions(argc, argv);
        validateSolverOptions(options, compiled_double_precision);
    } catch (const OptionsError &error) {
        std::cerr << error.what() << '\n';
        return 2;
    }

    const std::string &simulation_name = options.simulation_name;
    char mode = options.mode;
    const int F = options.frames_in;
    const int F_out = options.frames_out;
    const int max_iterations = options.max_iterations;
    int relaxation_steps = options.relaxation_steps;
    const int device_number = options.device_number;
    const bool requested_multicomponent = options.multicomponent;
    const bool requested_thin_film = options.thin_film;
    const bool requested_fixed_endpoints = options.fixed_endpoints;
    const ConvergenceCriteria &convergence = options.convergence;
    const std::string &convergence_report = options.convergence_report;
    
    // Disabling buffering to printf istantaneouly
    setbuf(stdout, NULL);

    GridGeometry grid{};
    try {
        grid = loadGridGeometry(simulation_name);
    } catch (const std::exception &error) {
        std::cerr << "Invalid input grid: " << error.what() << '\n';
        return 2;
    }
    if (grid.nx > 1024 || grid.ny > 1024) {
        std::cerr << "Nx and Ny must not exceed 1024.\n";
        return 2;
    }

    // Set the device
    int deviceCount = 0;
    MEPGL_GPU_CHECK(cudaGetDeviceCount(&deviceCount));

    printf("Detected %d CUDA Capable device(s)\n", deviceCount);
    if (device_number < 0 || device_number >= deviceCount) {
        std::cerr << "CUDA device " << device_number << " is not available.\n";
        return 2;
    }
    MEPGL_GPU_CHECK(cudaSetDevice(device_number));
    configureRuntime({static_cast<int>(grid.nx), static_cast<int>(grid.ny),
                      grid.spacing_x, grid.spacing_y, requested_multicomponent,
                      requested_thin_film});
    cudaDeviceProp deviceProp;
    MEPGL_GPU_CHECK(cudaGetDeviceProperties(&deviceProp, device_number));

    printf("\nUsing device %d: \"%s\"\n", device_number, deviceProp.name);

    printf("\nSimulation name: %s\n", &simulation_name[0]);

    // Create cusparse handle
    MEPGL_GPU_CHECK(cusparseCreate(&handle));

    /***********************ALLOCATE MEMORY**************************/

    // Domain
    real2 *r = new real2[Nxy];
        
    // Superconducting domain
    int *comp_domain = new int[Nxy];
    int *sc_domain = new int[Nxy];

    // Parameters
    real *a_1 = new real[Nxy];
    real *b_1 = new real[Nxy];
    real *m_xx_1 = new real[Nxy];
    real *m_yy_1 = new real[Nxy];
    
    real *a_2 = new real[Nxy];
    real *b_2 = new real[Nxy];
    real *m_xx_2 = new real[Nxy];
    real *m_yy_2 = new real[Nxy];
    
    real *q_1 = new real;
    real *q_2 = new real;
    real *eta = new real;
    real *gamma = new real;
    real *delta = new real;

    // External field
    real *h = new real[Nxy];
    
    // Fields
    real2 *psi_1 = new real2[F*Nxy];
    real2 *psi_2 = new real2[F*Nxy];
    real2 *a = new real2[F*Nxy];

    real2 *j_1 = new real2[F*Nxy];
    real2 *j_2 = new real2[F*Nxy];
    real *b = new real[F*Nxy];
    
    // Arc length and fenergy
    real *s = nullptr;
    real *s_jb = nullptr;
    real *fenergy = nullptr;
    
    MEPGL_GPU_CHECK(cudaMallocManaged(&s, F*sizeof(real)));
    MEPGL_GPU_CHECK(cudaMallocManaged(&s_jb, F*sizeof(real)));
    MEPGL_GPU_CHECK(cudaMallocManaged(&fenergy, F*sizeof(real)));

    // Device variables
    
    int *dev_comp_domain = nullptr; 
    int *dev_comp_nn_map = nullptr; 
    MEPGL_GPU_CHECK(cudaMalloc(&dev_comp_domain, Nxy*sizeof(int)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_comp_nn_map, Nxy*sizeof(int)));
    
    int *dev_sc_domain = nullptr; 
    int *dev_sc_nn_map = nullptr;
    MEPGL_GPU_CHECK(cudaMalloc(&dev_sc_domain, Nxy*sizeof(int)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_sc_nn_map, Nxy*sizeof(int)));

    // Parameters
    real *dev_a_1 = nullptr;
    real *dev_b_1 = nullptr;
    real *dev_m_xx_1 = nullptr;
    real *dev_m_yy_1 = nullptr;
    MEPGL_GPU_CHECK(cudaMalloc(&dev_a_1, Nxy*sizeof(real)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_b_1, Nxy*sizeof(real)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_m_xx_1, Nxy*sizeof(real)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_m_yy_1, Nxy*sizeof(real)));

    real *dev_a_2 = nullptr;
    real *dev_b_2 = nullptr;
    real *dev_m_xx_2 = nullptr;
    real *dev_m_yy_2 = nullptr;
    MEPGL_GPU_CHECK(cudaMalloc(&dev_a_2, Nxy*sizeof(real)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_b_2, Nxy*sizeof(real)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_m_xx_2, Nxy*sizeof(real)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_m_yy_2, Nxy*sizeof(real)));

    real *dev_q_1 = nullptr;
    real *dev_q_2 = nullptr;
    real *dev_eta = nullptr;
    real *dev_gamma = nullptr;
    real *dev_delta = nullptr;
    MEPGL_GPU_CHECK(cudaMalloc(&dev_q_1, sizeof(real)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_q_2, sizeof(real)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_eta, sizeof(real)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_gamma, sizeof(real)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_delta, sizeof(real)));

    real *dev_h = nullptr;
    MEPGL_GPU_CHECK(cudaMalloc(&dev_h, Nxy*sizeof(real)));

    real2 *dev_psi_1 = nullptr;
    real2 *dev_psi_2 = nullptr;
    real2 *dev_a = nullptr; 

    MEPGL_GPU_CHECK(cudaMalloc(&dev_psi_1, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_psi_2, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_a, F*Nxy*sizeof(real2)));
    
    real2 *dev_j_1 = nullptr;
    real2 *dev_j_2 = nullptr;
    real *dev_b = nullptr; 

    MEPGL_GPU_CHECK(cudaMalloc(&dev_j_1, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_j_2, F*Nxy*sizeof(real2)));
    MEPGL_GPU_CHECK(cudaMalloc(&dev_b, F*Nxy*sizeof(real)));
    
    // Load input data
    printf("Loading input data...  ");
    loadInput(simulation_name, F, Nx, Ny, r, comp_domain, sc_domain,
               a_1, b_1, m_xx_1, m_yy_1, a_2, b_2, m_xx_2, m_yy_2, h,
               q_1, q_2, eta, gamma, delta,
               psi_1, psi_2, a, requested_multicomponent);
    printf("done.\n\n");

    // Move loaded data to device
    MEPGL_GPU_CHECK(cudaMemcpy(dev_comp_domain, comp_domain, Nxy*sizeof(int), cudaMemcpyHostToDevice));
    MEPGL_GPU_CHECK(cudaMemcpy(dev_sc_domain, sc_domain, Nxy*sizeof(int), cudaMemcpyHostToDevice));

    MEPGL_GPU_CHECK(cudaMemcpy(dev_a_1, a_1, Nxy*sizeof(real), cudaMemcpyHostToDevice));
    MEPGL_GPU_CHECK(cudaMemcpy(dev_b_1, b_1, Nxy*sizeof(real), cudaMemcpyHostToDevice));
    MEPGL_GPU_CHECK(cudaMemcpy(dev_m_xx_1, m_xx_1, Nxy*sizeof(real), cudaMemcpyHostToDevice));
    MEPGL_GPU_CHECK(cudaMemcpy(dev_m_yy_1, m_yy_1, Nxy*sizeof(real), cudaMemcpyHostToDevice));

    if (requested_multicomponent) {
    MEPGL_GPU_CHECK(cudaMemcpy(dev_a_2, a_2, Nxy*sizeof(real), cudaMemcpyHostToDevice));
    MEPGL_GPU_CHECK(cudaMemcpy(dev_b_2, b_2, Nxy*sizeof(real), cudaMemcpyHostToDevice));
    MEPGL_GPU_CHECK(cudaMemcpy(dev_m_xx_2, m_xx_2, Nxy*sizeof(real), cudaMemcpyHostToDevice));
    MEPGL_GPU_CHECK(cudaMemcpy(dev_m_yy_2, m_yy_2, Nxy*sizeof(real), cudaMemcpyHostToDevice));
    }

    MEPGL_GPU_CHECK(cudaMemcpy(dev_q_1, q_1, sizeof(real), cudaMemcpyHostToDevice));
    MEPGL_GPU_CHECK(cudaMemcpy(dev_q_2, q_2, sizeof(real), cudaMemcpyHostToDevice));
    MEPGL_GPU_CHECK(cudaMemcpy(dev_eta, eta, sizeof(real), cudaMemcpyHostToDevice));
    MEPGL_GPU_CHECK(cudaMemcpy(dev_gamma, gamma, sizeof(real), cudaMemcpyHostToDevice));
    MEPGL_GPU_CHECK(cudaMemcpy(dev_delta, delta, sizeof(real), cudaMemcpyHostToDevice));

    MEPGL_GPU_CHECK(cudaMemcpy(dev_h, h, Nxy*sizeof(real), cudaMemcpyHostToDevice));
    MEPGL_GPU_CHECK(cudaMemcpy(dev_psi_1, psi_1, F*Nxy*sizeof(real2), cudaMemcpyHostToDevice));
    MEPGL_GPU_CHECK(cudaMemcpy(dev_a, a, F*Nxy*sizeof(real2), cudaMemcpyHostToDevice));

    if (requested_multicomponent) {
    MEPGL_GPU_CHECK(cudaMemcpy(dev_psi_2, psi_2, F*Nxy*sizeof(real2), cudaMemcpyHostToDevice));
    }
    MEPGL_GPU_CHECK(cudaDeviceSynchronize());

    // Build NN Map
    buildNearestNeighbourMap<<<gridSizeX, blockSizeX>>>(dev_comp_domain, dev_comp_nn_map);
    buildNearestNeighbourMap<<<gridSizeX, blockSizeX>>>(dev_sc_domain, dev_sc_nn_map);
    MEPGL_GPU_CHECK(cudaDeviceSynchronize());

    bool nlcg = true;
    
    computeFreeEnergy(F, dev_comp_nn_map, dev_sc_nn_map, 
                        dev_a_1, dev_b_1, dev_m_xx_1, dev_m_yy_1, 
                        dev_a_2, dev_b_2, dev_m_xx_2, dev_m_yy_2, 
                        dev_h, dev_q_1, dev_q_2, dev_eta, dev_gamma, dev_delta,
                        dev_a, dev_psi_1, dev_psi_2,
                        fenergy);

    computeJB(F, dev_comp_nn_map, dev_sc_nn_map,
                    dev_a_1, dev_b_1, dev_m_xx_1, dev_m_yy_1, 
                    dev_a_2, dev_b_2, dev_m_xx_2, dev_m_yy_2, 
                    dev_h, dev_q_1, dev_q_2,
                    dev_a, dev_psi_1, dev_psi_2,
                    dev_b, dev_j_1, dev_j_2);



    /************************************************** LOOP *****************************************************/

    bool stop_flag = false;
    char buffer[8];

    printf("┌──────┬────────────────┐ \n");
    printf("| Sys# |  Free Energy   | \n");        
    printf("├──────┼────────────────┤ \n");
    for(int n = 0; n<F; n+=max((F-1)/10,1)) 
        printf("|  %3.3d | %.8e | \n", n, fenergy[n]);
    printf("└──────┴────────────────┘ \n");

    printf("Starting MEP-MGL.\n\n");
 
    fcntl(0, F_SETFL, fcntl(0, F_GETFL) | O_NONBLOCK);
    
    auto check_exit = [&]() -> void{
        cudaSetDevice(device_number);

        while(true){
            usleep(200);
    
            if(stop_flag){
                break;
            }
    
            int numRead = read(0, buffer, 4);
            if(buffer[0]=='q'){
                printf("I am quitting! Please wait.\n");
                stop_flag = true;
                break;
            }
            
            else if(buffer[0]=='+'){
                relaxation_steps += 1;
                printf("relaxation_steps = %d\n", relaxation_steps);
            }
            
            else if(buffer[0]=='-'){
                if (relaxation_steps>1) relaxation_steps -= 1;
                printf("relaxation_steps = %d\n", relaxation_steps);
            }

            else if(buffer[0]=='C'){
                nlcg = !nlcg;
                printf("NLCG set %s", nlcg ? "ON" : "OFF");
            }

            buffer[0] = '\0';
        }    
    };

    std::thread input_thread(check_exit);

    // Set the device for the child thread
    cudaSetDevice(device_number);

    ConvergenceResult convergence_result = loop(stop_flag, simulation_name,
        max_iterations, relaxation_steps, F,
        dev_comp_nn_map, dev_sc_nn_map, 
        dev_a_1, dev_b_1, dev_m_xx_1, dev_m_yy_1,
        dev_a_2, dev_b_2, dev_m_xx_2, dev_m_yy_2,
        dev_h, dev_q_1, dev_q_2, dev_eta, dev_gamma, dev_delta,
        dev_a, dev_psi_1, dev_psi_2,
        dev_b, dev_j_1, dev_j_2,
        fenergy, s, s_jb,
        nlcg, mode, requested_multicomponent, requested_fixed_endpoints,
        convergence);
    
    stop_flag = true;

    if(input_thread.joinable()){
        input_thread.join();
        cudaSetDevice(device_number);
    }

    
    /********************************SAVE DATA AND FREE MEMORY**************************************************/
  
    if (F_out != F){
        arcLength(Nxy, F, s, dev_a, dev_psi_1, dev_psi_2, requested_multicomponent);
        computeJB(F, dev_comp_nn_map, dev_sc_nn_map,
            dev_a_1, dev_b_1, dev_m_xx_1, dev_m_yy_1,
            dev_a_2, dev_b_2, dev_m_xx_2, dev_m_yy_2,
            dev_h, dev_q_1, dev_q_2,
            dev_a, dev_psi_1, dev_psi_2,
            dev_b, dev_j_1, dev_j_2);
        arcLengthJB(Nxy, F, s_jb, dev_b, dev_j_1, dev_j_2, requested_multicomponent);

        // Realloc memory
        real2 *dev_a_new;
        real2 *dev_psi_1_new;
        real2 *dev_psi_2_new;
        real *dev_b_new;
        real2 *dev_j_1_new;
        real2 *dev_j_2_new;

        MEPGL_GPU_CHECK(cudaMalloc(&dev_a_new,     F_out*Nxy*sizeof(real2)));
        MEPGL_GPU_CHECK(cudaMalloc(&dev_psi_1_new, F_out*Nxy*sizeof(real2)));
        MEPGL_GPU_CHECK(cudaMalloc(&dev_psi_2_new, F_out*Nxy*sizeof(real2)));
        MEPGL_GPU_CHECK(cudaMalloc(&dev_b_new,     F_out*Nxy*sizeof(real)));
        MEPGL_GPU_CHECK(cudaMalloc(&dev_j_1_new,   F_out*Nxy*sizeof(real2)));
        MEPGL_GPU_CHECK(cudaMalloc(&dev_j_2_new,   F_out*Nxy*sizeof(real2)));

        redistributeLinear(handle, Nxy, F, S, dev_a, dev_psi_1, dev_psi_2, F_out, dev_a_new, dev_psi_1_new, dev_psi_2_new, requested_multicomponent);

        MEPGL_GPU_CHECK(cudaFree(dev_a));
        MEPGL_GPU_CHECK(cudaFree(dev_psi_1));
        MEPGL_GPU_CHECK(cudaFree(dev_psi_2));
        MEPGL_GPU_CHECK(cudaFree(dev_b));
        MEPGL_GPU_CHECK(cudaFree(dev_j_1));
        MEPGL_GPU_CHECK(cudaFree(dev_j_2));
        MEPGL_GPU_CHECK(cudaFree(s));
        MEPGL_GPU_CHECK(cudaFree(s_jb));
        MEPGL_GPU_CHECK(cudaFree(fenergy));

        dev_a = dev_a_new;
        dev_psi_1 = dev_psi_1_new;
        dev_psi_2 = dev_psi_2_new;
        dev_b = dev_b_new;
        dev_j_1 = dev_j_1_new;
        dev_j_2 = dev_j_2_new;

        MEPGL_GPU_CHECK(cudaMallocManaged(&s,   F_out*sizeof(real)));
        MEPGL_GPU_CHECK(cudaMallocManaged(&s_jb,   F_out*sizeof(real)));
        MEPGL_GPU_CHECK(cudaMallocManaged(&fenergy,   F_out*sizeof(real)));

        // Compute arc length
        // printf("System |  Delta s  | Delta sJB |\n");
        // for(int n=1; n<F_out; n++){
        //     printf("   %3d | %9.7f | %9.7f |\n", n, s[n] - s[n-1], s_jb[n] - s_jb\[n-1]);
        // }

        delete[] a;
        delete[] psi_1;
        delete[] psi_2;
        delete[] b;
        delete[] j_1;
        delete[] j_2;        

        a = new real2[F_out*Nxy];
        psi_1 = new real2[F_out*Nxy];
        psi_2 = new real2[F_out*Nxy];
        b = new real[F_out*Nxy];
        j_1 = new real2[F_out*Nxy];
        j_2 = new real2[F_out*Nxy];
    }
           
    computeFreeEnergy(F_out, dev_comp_nn_map, dev_sc_nn_map, 
        dev_a_1, dev_b_1, dev_m_xx_1, dev_m_yy_1, 
        dev_a_2, dev_b_2, dev_m_xx_2, dev_m_yy_2, 
        dev_h, dev_q_1, dev_q_2, dev_eta, dev_gamma, dev_delta,
        dev_a, dev_psi_1, dev_psi_2,
        fenergy);

    computeJB(F_out, dev_comp_nn_map, dev_sc_nn_map,
        dev_a_1, dev_b_1, dev_m_xx_1, dev_m_yy_1, 
        dev_a_2, dev_b_2, dev_m_xx_2, dev_m_yy_2, 
        dev_h, dev_q_1, dev_q_2,
        dev_a, dev_psi_1, dev_psi_2,
        dev_b, dev_j_1, dev_j_2);

    // Print final energy
    printf("┌──────┬────────────────┐ \n");
    printf("| Sys# |  Free Energy   | \n");        
    printf("├──────┼────────────────┤ \n");
    for(int n = 0; n<F; n+=max((F-1)/10,1)) 
        printf("|  %3.3d | %.8e | \n", n, fenergy[n]);
    printf("└──────┴────────────────┘ \n");

    // Copying back to host
    MEPGL_GPU_CHECK(cudaMemcpy(a, dev_a, F_out*Nxy*sizeof(real2), cudaMemcpyDeviceToHost));
    MEPGL_GPU_CHECK(cudaMemcpy(psi_1, dev_psi_1, F_out*Nxy*sizeof(real2), cudaMemcpyDeviceToHost));
    MEPGL_GPU_CHECK(cudaMemcpy(psi_2, dev_psi_2, F_out*Nxy*sizeof(real2), cudaMemcpyDeviceToHost));
    MEPGL_GPU_CHECK(cudaMemcpy(b, dev_b, F_out*Nxy*sizeof(real), cudaMemcpyDeviceToHost));
    MEPGL_GPU_CHECK(cudaMemcpy(j_1, dev_j_1, F_out*Nxy*sizeof(real2), cudaMemcpyDeviceToHost));
    MEPGL_GPU_CHECK(cudaMemcpy(j_2, dev_j_2, F_out*Nxy*sizeof(real2), cudaMemcpyDeviceToHost));

    // Save results
    printf("Saving results...  ");
    saveOutput(simulation_name, F_out, Nx, Ny, r, comp_domain, sc_domain,
        a_1, b_1, m_xx_1, m_yy_1, a_2, b_2, m_xx_2, m_yy_2, h,
        q_1, q_2, eta, gamma, delta,
        psi_1, psi_2, a,
        j_1, j_2, b,
        fenergy, s, s_jb, requested_multicomponent);
    printf("done.\n");

    writeConvergenceReport(
        convergence_report, convergence, convergence_result, max_iterations);

    // Free GPU memory
    MEPGL_GPU_CHECK(cudaFree(dev_comp_domain));
    MEPGL_GPU_CHECK(cudaFree(dev_comp_nn_map));

    MEPGL_GPU_CHECK(cudaFree(dev_sc_domain));
    MEPGL_GPU_CHECK(cudaFree(dev_sc_nn_map));

    MEPGL_GPU_CHECK(cudaFree(dev_a_1));
    MEPGL_GPU_CHECK(cudaFree(dev_b_1));
    MEPGL_GPU_CHECK(cudaFree(dev_m_xx_1));
    MEPGL_GPU_CHECK(cudaFree(dev_m_yy_1));

    MEPGL_GPU_CHECK(cudaFree(dev_a_2));
    MEPGL_GPU_CHECK(cudaFree(dev_b_2));
    MEPGL_GPU_CHECK(cudaFree(dev_m_xx_2));
    MEPGL_GPU_CHECK(cudaFree(dev_m_yy_2));

    MEPGL_GPU_CHECK(cudaFree(dev_q_1));
    MEPGL_GPU_CHECK(cudaFree(dev_q_2));
    MEPGL_GPU_CHECK(cudaFree(dev_eta));
    MEPGL_GPU_CHECK(cudaFree(dev_gamma));
    MEPGL_GPU_CHECK(cudaFree(dev_delta));

    MEPGL_GPU_CHECK(cudaFree(dev_h));
    
    MEPGL_GPU_CHECK(cudaFree(dev_psi_1));
    MEPGL_GPU_CHECK(cudaFree(dev_psi_2));
    MEPGL_GPU_CHECK(cudaFree(dev_a));

    MEPGL_GPU_CHECK(cudaFree(dev_j_1));
    MEPGL_GPU_CHECK(cudaFree(dev_j_2));
    MEPGL_GPU_CHECK(cudaFree(dev_b));

    MEPGL_GPU_CHECK(cudaFree(s));
    MEPGL_GPU_CHECK(cudaFree(s_jb));
    MEPGL_GPU_CHECK(cudaFree(fenergy));

    // Free host memory
    delete[] r;
    delete[] sc_domain;
    delete[] comp_domain;

    delete[] a_1;
    delete[] b_1;
    delete[] m_xx_1;
    delete[] m_yy_1;
        
    delete[] a_2;
    delete[] b_2;
    delete[] m_xx_2;
    delete[] m_yy_2;
        
    delete[] q_1;
    delete[] q_2;
    delete[] eta;    
    delete[] gamma;
    delete[] delta;

    delete[] h;

    delete[] psi_1;
    delete[] psi_2;
    delete[] a;   
    
    delete[] j_1;
    delete[] j_2;
    delete[] b;   

    printf("Finished\n");

    // Reset device and exit
    cudaDeviceReset();
    return 0;
}
