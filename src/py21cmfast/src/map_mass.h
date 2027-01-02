
#include "EmissivityFields.h"
#include "HaloCatalog.h"
#include "OutputStructs.h"
#include "scaling_relations.h"

#ifdef __cplusplus
extern "C" {
#endif

void move_grid_masses(double redshift, float *dens_pointer, int dens_dim[3], float *vel_pointers[3],
                      float *vel_pointers_2LPT[3], int vel_dim[3], double *resampled_box,
                      int out_dim[3]);

void move_integral_emissivities(double redshift, float *dens_pointer, int dens_dim[3],
                                float *vel_pointers[3], float *vel_pointers_2LPT[3], int vel_dim[3],
                                EmissivityFields *emissivity_fields, int out_dim[3], double M_min,
                                double M_max, float *log10_mturn_acg_grid,
                                float *log10_mturn_mcg_grid, ScalingConstants *consts);

void move_halo_emissivities(double redshift, HaloCatalog *halos, float *vel_pointers[3],
                            float *vel_pointers_2LPT[3], int vel_dim[3], float *mturn_acg_grid,
                            float *mturn_mcg_grid, EmissivityFields *emissivity_fields,
                            int out_dim[3], ScalingConstants *consts);

double cic_read_float_wrapper(float *box, double pos[3], int box_dim[3]);

#ifdef __cplusplus
}
#endif
