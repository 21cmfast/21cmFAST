/* Function prototypes and definitions used in the fourier transforms */
#ifndef _DFT_H
#define _DFT_H

#include <complex.h>
#include <fftw3.h>
#include <omp.h>

#include "InputParameters.h"

#ifdef __cplusplus
extern "C" {
#endif
int dft_c2r_cube(bool use_wisdom, int dim, int dim_los, int n_threads, fftwf_complex *box);
int dft_r2c_cube(bool use_wisdom, int dim, int dim_los, int n_threads, fftwf_complex *box);
int CreateFFTWWisdoms();
void clean_fftw();
int test_dft_cube(int dim, int n_threads, int n_repeat);

#ifdef __cplusplus
}
#endif
#endif
