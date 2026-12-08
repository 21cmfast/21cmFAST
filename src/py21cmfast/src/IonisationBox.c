// Re-write of find_HII_bubbles.c for being accessible within the MCMC
#include "IonisationBox.h"

#include <complex.h>
#include <fftw3.h>
#include <gsl/gsl_randist.h>
#include <gsl/gsl_rng.h>
#include <math.h>
#include <omp.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "Constants.h"
#include "InitialConditions.h"
#include "InputParameters.h"
#include "OutputStructs.h"
#include "bubble_helper_progs.h"
#include "cexcept.h"
#include "cosmology.h"
#include "cuda/cuda_api.h"
#include "debugging.h"
#include "dft.h"
#include "exceptions.h"
#include "filtering.h"
#include "heating_helper_progs.h"
#include "hmf.h"
#include "indexing.h"
#include "interp_tables.h"
#include "logger.h"
#include "photoncons.h"
#include "recombinations.h"
#include "thermochem.h"

#define LOG10_MTURN_MAX ((double)(10))  // maximum mturn limit enforced on grids
#define HII_ROUND_ERR (1e-5)            // do not run excursion-set below this expected HII fraction

// Parameters for the ionisation box calculations
struct IonBoxConstants {
    // redshift constants
    double redshift;
    double stored_redshift;
    double prev_redshift;
    double growth_factor;
    double prev_growth_factor;
    double photoncons_adjustment_factor;
    double dz;
    double fabs_dtdz;

    // compound/alternate flags
    bool fix_mean;
    bool mass_dep_zeta;
    bool filter_recombinations;
    bool lagrangian_source_grids;
    bool need_mcgs_nion;
    int hii_filter;

    // astro parameters
    ScalingConstants scale_consts;
    double T_re;

    // astro calculated values
    double mfp_meandens;
    double gamma_prefactor;
    double nion_prefactor_acg;
    double nion_prefactor_mcg;

    double TK_nofluct;
    double adia_TK_term;

    // HMF limits
    double M_min;
    double lnMmin;
    double M_max_gl;
    double lnMmax_gl;
    double sigma_minmass;

    // dimensions
    double pixel_length;
    double pixel_mass;
};

// TODO: Something like these structs should also replace the globals in SpinTemperature.c

// TODO: consider the case of having Radiusspec as array of structs (current)
//   vs struct of arrays. The former allows you to pass a single struct into each function
//   without an index so they don't need to know about other radii.
//   The second is simpler to understand/work with in terms of allocation/scoping
struct RadiusSpec {
    // calculated and stored at the beginning
    double R;
    double M_max_R;
    double ln_M_max_R;
    double sigma_maxmass;
    int R_index;

    // calculated within the loop
    double nion_conditional_ave_acg;
    double nion_conditional_ave_mcg;
};

// this struct should hold all the pointers to grids which need to be filtered
struct FilteredGrids {
    // Always Used
    fftwf_complex *deltax_unfiltered, *deltax_filtered;

    // Used when TS_FLUCT==True
    fftwf_complex *xe_unfiltered, *xe_filtered;

    // Used when using recombination and CELL_RECOMB=False
    fftwf_complex *N_rec_unfiltered, *N_rec_filtered;

    // Used when USE_MCGS==True and SOURCE_MODEL=='E-INTEGRAL'
    fftwf_complex *prev_deltax_unfiltered, *prev_deltax_filtered;
    fftwf_complex *log10_mturn_acg_grid_unfiltered, *log10_mturn_acg_grid_filtered;
    fftwf_complex *log10_mturn_mcg_grid_unfiltered, *log10_mturn_mcg_grid_filtered;

    // Used when SOURCE_MODEL=='L-INTEGRAL'
    fftwf_complex *stars_unfiltered, *stars_filtered;
    fftwf_complex *sfr_unfiltered, *sfr_filtered;
};

void set_ionbox_constants(double redshift, double prev_redshift, struct IonBoxConstants *consts) {
    consts->redshift = redshift;
    consts->prev_redshift = prev_redshift;
    // defaults for no photoncons
    consts->stored_redshift = redshift;
    consts->photoncons_adjustment_factor = 1.;

    // dz is only used if inhomo_reco
    // On the first step we assume a dz determined by ZPRIME_STEP_FACTOR
    if (prev_redshift < 1)
        consts->dz = (1. + redshift) * (simulation_options_global->ZPRIME_STEP_FACTOR - 1.);
    else
        consts->dz = prev_redshift - redshift;

    ScalingConstants sc;
    set_scaling_constants(redshift, &sc, true);
    consts->scale_consts = sc;

    // recombination_rate returns in units (1e15s)^-1
    consts->fabs_dtdz = fabs(dtdz(redshift)) / 1e15;
    consts->growth_factor = sc.growth_factor;
    consts->prev_growth_factor = dicke(prev_redshift);

    // whether to fix *integrated* (not sampled) galaxy properties to the expected mean
    //   constant for now, to be a flag later
    consts->mass_dep_zeta = source_model_is_mass_dependent(matter_options_global->SOURCE_MODEL);
    consts->lagrangian_source_grids =
        source_model_uses_lagrangian_grids(matter_options_global->SOURCE_MODEL);
    consts->fix_mean = !consts->lagrangian_source_grids;  // for now, opposite of above
    consts->need_mcgs_nion = !consts->lagrangian_source_grids && astro_options_global->USE_MCGS;
    consts->filter_recombinations = uses_recombination(astro_options_global->RECOMB_MODEL) &&
                                    !astro_options_global->CELL_RECOMB;

    consts->hii_filter = astro_options_global->HII_FILTER;
    consts->T_re = astro_params_global->T_RE;

    // MFP USED FOR THE EXPNENTIAL FILTER
    // Yuxiang's evolving Rmax for MFP in ionised regions fit from Songaila+2010
    //  if(astro_options_global->USE_EXP_FILTER){
    //      if (redshift > 6)
    //          consts->mfp_meandens = 25.483241248322766 / cosmo_params_global->hlittle;
    //      else
    //          consts->mfp_meandens = 112 / cosmo_params_global->hlittle * pow( (1.+redshift) / 5.
    //          , -4.4);
    //      LOG_DEBUG("Set mfp = %.4e",consts->mfp_meandens);
    //  }
    // Constant MFP
    consts->mfp_meandens = 25.483241248322766 / cosmo_params_global->hlittle;

    // set the nion prefactors (to retrieve the "collapsed fraction")
    consts->nion_prefactor_acg = consts->mass_dep_zeta
                                     ? sc.fstar_10_acg * sc.fesc_10_acg * sc.pop2_ion
                                     : astro_params_global->HII_EFF_FACTOR;
    consts->nion_prefactor_mcg = sc.fstar_7_mcg * sc.fesc_7_mcg * sc.pop3_ion;

    // set the minimum source mass
    consts->M_min = minimum_source_mass(redshift, false);
    consts->lnMmin = log(consts->M_min);
    consts->lnMmax_gl = log(M_MAX_INTEGRAL);
    consts->sigma_minmass = sigma_z0(consts->M_min);

    // global TK and adiabatic terms for temperature without the Ts Calculation
    // final temperature = TK * (1+cT_ad*delta)
    if (!astro_options_global->USE_TS_FLUCT) {
        consts->TK_nofluct = T_RECFAST(redshift, 0);
        // finding the adiabatic index at the initial redshift from 2302.08506 to fix adiabatic
        // fluctuations.
        consts->adia_TK_term = cT_approx(redshift);
    }
    consts->pixel_length =
        simulation_options_global->BOX_LEN / (double)simulation_options_global->HII_DIM;
    consts->pixel_mass = cosmo_params_global->OMm * RHOcrit * pow(consts->pixel_length, 3);

    consts->gamma_prefactor = pow(1 + redshift, 2) * physconst.cm_per_Mpc * physconst.sigma_HI *
                              astro_params_global->ALPHA_UVB /
                              (astro_params_global->ALPHA_UVB + 2.75) * N_b0 / 1.0e-12;
    if (consts->lagrangian_source_grids)
        consts->gamma_prefactor /= RHOcrit * cosmo_params_global->OMb;
    else if (source_model_is_mass_dependent(matter_options_global->SOURCE_MODEL))
        consts->gamma_prefactor = consts->gamma_prefactor / (sc.sfr_timescale);
    else {
        // TODO: The usage of t_STAR in the mass-independent source model seems inconsistent,
        // especially with how we compute the SFRD in EmissivityFields.c.
        consts->gamma_prefactor =
            consts->gamma_prefactor / astro_params_global->t_STAR / t_hubble(redshift);
    }

    LOG_SUPER_DEBUG("Gamma Prefactor %.3e", consts->gamma_prefactor);
}

void allocate_fftw_grids(struct FilteredGrids **fg_struct) {
    *fg_struct = malloc(sizeof(**fg_struct));

    (*fg_struct)->deltax_unfiltered =
        (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
    (*fg_struct)->deltax_filtered =
        (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);

    if (source_model_uses_eulerian_grids(matter_options_global->SOURCE_MODEL)) {
        if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
            (*fg_struct)->log10_mturn_acg_grid_unfiltered =
                (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
            (*fg_struct)->log10_mturn_acg_grid_filtered =
                (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        }
        if (astro_options_global->USE_MCGS) {
            (*fg_struct)->prev_deltax_unfiltered =
                (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
            (*fg_struct)->prev_deltax_filtered =
                (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);

            (*fg_struct)->log10_mturn_mcg_grid_unfiltered =
                (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
            (*fg_struct)->log10_mturn_mcg_grid_filtered =
                (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        }
    }

    if (astro_options_global->USE_TS_FLUCT) {
        (*fg_struct)->xe_unfiltered =
            (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        (*fg_struct)->xe_filtered =
            (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
    }

    if (uses_recombination(astro_options_global->RECOMB_MODEL) &&
        !astro_options_global->CELL_RECOMB) {
        (*fg_struct)->N_rec_unfiltered = (fftwf_complex *)fftwf_malloc(
            sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);  // cumulative number of recombinations
        (*fg_struct)->N_rec_filtered =
            (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
    }

    if (source_model_uses_lagrangian_grids(matter_options_global->SOURCE_MODEL)) {
        (*fg_struct)->stars_unfiltered =
            (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        (*fg_struct)->stars_filtered =
            (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);

        if (uses_recombination(astro_options_global->RECOMB_MODEL)) {
            (*fg_struct)->sfr_unfiltered =
                (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
            (*fg_struct)->sfr_filtered =
                (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        }
    }
    // TODO: check for null pointers and throw errors
}

void free_fftw_grids(struct FilteredGrids *fg_struct) {
    fftwf_free(fg_struct->deltax_unfiltered);
    fftwf_free(fg_struct->deltax_filtered);

    if (source_model_uses_eulerian_grids(matter_options_global->SOURCE_MODEL)) {
        if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
            fftwf_free(fg_struct->log10_mturn_acg_grid_unfiltered);
            fftwf_free(fg_struct->log10_mturn_acg_grid_filtered);
        }
        if (astro_options_global->USE_MCGS) {
            fftwf_free(fg_struct->prev_deltax_unfiltered);
            fftwf_free(fg_struct->prev_deltax_filtered);

            fftwf_free(fg_struct->log10_mturn_mcg_grid_unfiltered);
            fftwf_free(fg_struct->log10_mturn_mcg_grid_filtered);
        }
    }
    if (astro_options_global->USE_TS_FLUCT) {
        fftwf_free(fg_struct->xe_unfiltered);
        fftwf_free(fg_struct->xe_filtered);
    }
    if (uses_recombination(astro_options_global->RECOMB_MODEL) &&
        !astro_options_global->CELL_RECOMB) {
        fftwf_free(fg_struct->N_rec_unfiltered);
        fftwf_free(fg_struct->N_rec_filtered);
    }

    if (source_model_uses_lagrangian_grids(matter_options_global->SOURCE_MODEL)) {
        fftwf_free(fg_struct->stars_unfiltered);
        fftwf_free(fg_struct->stars_filtered);
        if (uses_recombination(astro_options_global->RECOMB_MODEL)) {
            fftwf_free(fg_struct->sfr_unfiltered);
            fftwf_free(fg_struct->sfr_filtered);
        }
    }

    free(fg_struct);
}

// fill fftwf boxes, do the r2c transform and normalise
// TODO: check for some invalid limit values to skip the clipping step
void prepare_box_for_filtering(float *input_box, fftwf_complex *output_c_box, double const_factor,
                               double limit_min, double limit_max) {
    int i, j, k;
    index_huge ct;
    // NOTE: Meraxes just applies a pointer cast box = (fftwf_complex *) input. Figure out why this
    // works. They pad the input by a factor of 2 to cover the complex part, but from the type I
    // thought it would be stored [(r,c),(r,c)...] Not [(r,r,r,r....),(c,c,c....)] so the alignment
    // should be wrong
    int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                      HII_D_PARA};
#pragma omp parallel private(i, j, k) num_threads(simulation_options_global -> N_THREADS)
    {
        index_huge index, index_f;
        double curr_cell;
#pragma omp for collapse(3)
        for (i = 0; i < box_dim[0]; i++) {
            for (j = 0; j < box_dim[1]; j++) {
                for (k = 0; k < box_dim[2]; k++) {
                    index = grid_index_general(i, j, k, box_dim);
                    index_f = grid_index_fftw_r(i, j, k, box_dim);
                    curr_cell = input_box[index] * const_factor;
                    // clipping
                    *((float *)output_c_box + index_f) =
                        fmax(fmin(curr_cell, limit_max), limit_min);
                }
            }
        }
    }
    // Transform unfiltered box to k-space to prepare for filtering
    dft_r2c_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                 HII_D_PARA, simulation_options_global->N_THREADS, output_c_box);

// divide by pixel number in preparation for later inverse transform
#pragma omp parallel for private(ct) num_threads(simulation_options_global->N_THREADS)
    for (ct = 0; ct < HII_KSPACE_NUM_PIXELS; ct++) {
        output_c_box[ct] /= (float)HII_TOT_NUM_PIXELS;
    }
}

// Populating a previous box which has the required fields for the first snapshot:
//  Since the values of all arrays should be passed in as zero, we only assign special
//  first snapshot values here
void setup_first_z_prevbox(IonizedBox *previous_ionize_box, PerturbedField *previous_perturb,
                           int n_radii) {
    LOG_DEBUG("first redshift, do some initialization");
    int i, j, k;
    index_huge ct;
    int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                      HII_D_PARA};

// z_reion is used in all cases
#pragma omp parallel shared(previous_ionize_box) private(i, j, k, ct) \
    num_threads(simulation_options_global -> N_THREADS)
    {
#pragma omp for
        for (i = 0; i < simulation_options_global->HII_DIM; i++) {
            for (j = 0; j < simulation_options_global->HII_DIM; j++) {
                for (k = 0; k < HII_D_PARA; k++) {
                    ct = grid_index_general(i, j, k, box_dim);
                    previous_ionize_box->z_reion[ct] = -1.0;
                }
            }
        }
    }

    // previous Gamma12 is used for reionisation feedback when USE_MCGS
    // previous delta and Nion are used for the trapezoidal integral when USE_MCGS=True
    if (astro_options_global->USE_MCGS) {
        previous_ionize_box->nion_unconditional_acg = 0.0;
        previous_ionize_box->nion_unconditional_mcg = 0.0;
#pragma omp parallel private(ct) num_threads(simulation_options_global -> N_THREADS)
        {
#pragma omp for
            for (ct = 0; ct < HII_TOT_NUM_PIXELS; ct++) {
                previous_perturb->density[ct] = -1.5;  // Makes Nion == 0.
            }
        }
    }
}

// TODO: This functions is almost identical to get_log10_turnovers in EmissivityFields.c
// (the main difference is that here we work with arrays with FFT padding).
// It would be nice to merge them into a single function
void calculate_mcrit_boxes(IonizedBox *prev_ionbox, TsBox *spin_temp, InitialConditions *ini_boxes,
                           struct IonBoxConstants *consts, fftwf_complex *log10_mturn_acg_grid,
                           fftwf_complex *log10_mturn_mcg_grid, double *log10_mturn_acg_avg_out,
                           double *log10_mturn_mcg_avg_out) {
    double log10_mturn_mcg_avg = 0., log10_mturn_acg_avg = 0.;
    // If we either use mini-halos or reionization feedback, we need to compute the local
    // fluctuating turnover mass at every cell. The mean of the log10 of these turnover mass
    // fields is then computed from averaging over the box
    if (astro_options_global->USE_MCGS ||
        astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
        int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                          HII_D_PARA};

#pragma omp parallel num_threads(simulation_options_global->N_THREADS)
        {
            int x, y, z;
            index_huge index, index_f;
            float J21_val = 0., Gamma12_val = 0., zre_val = 0.;
            float curr_vcb = consts->scale_consts.vcb_const;
            float M_turn_acg;
            float M_turn_mcg;

#pragma omp for reduction(+ : log10_mturn_acg_avg, log10_mturn_mcg_avg)
            for (x = 0; x < box_dim[0]; x++) {
                for (y = 0; y < box_dim[1]; y++) {
                    for (z = 0; z < box_dim[2]; z++) {
                        index = grid_index_general(x, y, z, box_dim);
                        index_f = grid_index_fftw_r(x, y, z, box_dim);
                        if (matter_options_global->V_CB_MODEL == V_CB_MODEL_FLUCTS &&
                            astro_options_global->USE_MCGS) {
                            curr_vcb = ini_boxes->lowres_vcb[index];
                        }
                        if (consts->redshift < simulation_options_global->Z_HEAT_MAX) {
                            if (astro_options_global->USE_MCGS) {
                                J21_val = spin_temp->J_21_LW[index];
                            }
                            if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
                                Gamma12_val = prev_ionbox->ionisation_rate_G12[index];
                                zre_val = prev_ionbox->z_reion[index];
                            }
                        }

                        compute_mturns_inhomogeneous(
                            consts->redshift, consts->scale_consts.mturn_acg_homogeneous, J21_val,
                            curr_vcb, Gamma12_val, zre_val, &M_turn_acg, &M_turn_mcg);

                        if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
                            *((float *)log10_mturn_acg_grid + index_f) = log10(M_turn_acg);
                            log10_mturn_acg_avg += log10(M_turn_acg);
                        }
                        if (astro_options_global->USE_MCGS) {
                            *((float *)log10_mturn_mcg_grid + index_f) = log10(M_turn_mcg);
                            log10_mturn_mcg_avg += log10(M_turn_mcg);
                        }
                    }
                }
            }
        }
    }
    if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
        *log10_mturn_acg_avg_out = log10_mturn_acg_avg / HII_TOT_NUM_PIXELS;
    } else {
        *log10_mturn_acg_avg_out = log10(consts->scale_consts.mturn_acg_homogeneous);
    }
    if (astro_options_global->USE_MCGS) {
        *log10_mturn_mcg_avg_out = log10_mturn_mcg_avg / HII_TOT_NUM_PIXELS;
    } else {
        *log10_mturn_mcg_avg_out = 0.;  // dummy value for the USE_MCGS = false branch
    }
}

// Determine the normalisation for the excursion set algorithm
// When USE_MCGS==True, we do a trapezoidal integration, where we take
// N_ion = N_ion(z_current,Mturn_current) - N_ion(z_previous,Mturn_current) +
// N_ion(z_previous,Mturn_previous) all mturns are average log10 over the the `limit` outputs are
// set to the total value at the maximum redshift and current turnover, these form a lower limit on
// any grid cell
void set_unconditional_nion(struct IonBoxConstants *c, IonizedBox *prev_box, IonizedBox *curr_box,
                            double mturn_acg, double mturn_mcg, double *nion_limit_acg,
                            double *nion_limit_mcg) {
    double nion_curr_acg = 0., nion_prev_acg = 0., nion_curr_mcg = 0., nion_prev_mcg = 0.;
    ScalingConstants *sc_ptr = &(c->scale_consts);
    nion_curr_acg = nion_unconditional_acg(c->redshift, c->lnMmin, c->lnMmax_gl, mturn_acg, sc_ptr);
    *nion_limit_acg = nion_unconditional_acg(simulation_options_global->Z_HEAT_MAX, c->lnMmin,
                                             c->lnMmax_gl, mturn_acg, sc_ptr);

    if (astro_options_global->USE_MCGS) {
        if (prev_box->nion_unconditional_acg < 1e-4) {
            // we don't have enough ionising radiation in the previous snapshot, just take the
            // current value
            curr_box->nion_unconditional_acg = nion_curr_acg;
        } else {
            nion_prev_acg = nion_unconditional_acg(c->prev_redshift, c->lnMmin, c->lnMmax_gl,
                                                   mturn_acg, sc_ptr);
            curr_box->nion_unconditional_acg =
                prev_box->nion_unconditional_acg + nion_curr_acg - nion_prev_acg;
        }
        nion_curr_mcg = nion_unconditional_mcg(c->redshift, c->lnMmin, c->lnMmax_gl, mturn_acg,
                                               mturn_mcg, sc_ptr);
        if (prev_box->nion_unconditional_mcg < 1e-4) {
            curr_box->nion_unconditional_mcg = nion_curr_mcg;
        } else {
            nion_prev_mcg = nion_unconditional_mcg(c->prev_redshift, c->lnMmin, c->lnMmax_gl,
                                                   mturn_acg, mturn_mcg, sc_ptr);
            curr_box->nion_unconditional_mcg =
                prev_box->nion_unconditional_mcg + nion_curr_mcg - nion_prev_mcg;
        }
        *nion_limit_mcg = nion_unconditional_mcg(simulation_options_global->Z_HEAT_MAX, c->lnMmin,
                                                 c->lnMmax_gl, mturn_acg, mturn_mcg, sc_ptr);
    } else {
        curr_box->nion_unconditional_acg = nion_curr_acg;
        curr_box->nion_unconditional_mcg = 0.;
    }

    if (isfinite(curr_box->nion_unconditional_acg) == 0 || curr_box->nion_unconditional_acg < 0) {
        LOG_ERROR("Unconditional N_ion is invalid");
        LOG_ERROR("prev box %g prev intgrl %g curr intrgl %g --> %g",
                  prev_box->nion_unconditional_acg, nion_prev_acg, nion_curr_acg,
                  curr_box->nion_unconditional_acg);
        Throw(InfinityorNaNError);
    }
    LOG_SUPER_DEBUG("excursion set normalisation, nion_unconditional_acg: %e",
                    curr_box->nion_unconditional_acg);

    if (astro_options_global->USE_MCGS) {
        if (isfinite(curr_box->nion_unconditional_mcg) == 0 ||
            curr_box->nion_unconditional_mcg < 0) {
            LOG_ERROR("Unconditional N_ion is invalid");
            LOG_ERROR("prev box %g prev intgrl %g curr intrgl %g --> %g",
                      prev_box->nion_unconditional_mcg, nion_prev_mcg, nion_curr_mcg,
                      curr_box->nion_unconditional_mcg);
            Throw(InfinityorNaNError);
        }
        LOG_SUPER_DEBUG("excursion set normalisation, nion_unconditional_mcg: %e",
                        curr_box->nion_unconditional_mcg);
    }
}

double set_fully_neutral_box(IonizedBox *box, TsBox *spin_temp, PerturbedField *perturbed_field,
                             struct IonBoxConstants *consts) {
    double global_xH = 0.;
    index_huge ct;
    if (astro_options_global->USE_TS_FLUCT) {
#pragma omp parallel private(ct) num_threads(simulation_options_global -> N_THREADS)
        {
#pragma omp for reduction(+ : global_xH)
            for (ct = 0; ct < HII_TOT_NUM_PIXELS; ct++) {
                box->neutral_fraction[ct] =
                    1. - spin_temp->xray_ionised_fraction[ct];  // convert from x_e to xH
                global_xH += box->neutral_fraction[ct];
                if (!matter_options_global->MINIMIZE_MEMORY) {
                    box->kinetic_temperature[ct] = spin_temp->kinetic_temp_neutral[ct];
                }
            }
        }
        global_xH /= (double)HII_TOT_NUM_PIXELS;
    } else {
        global_xH = 1. - xion_RECFAST(consts->redshift, 0);
#pragma omp parallel private(ct) num_threads(simulation_options_global -> N_THREADS)
        {
#pragma omp for
            for (ct = 0; ct < HII_TOT_NUM_PIXELS; ct++) {
                box->neutral_fraction[ct] = global_xH;
                if (!matter_options_global->MINIMIZE_MEMORY) {
                    box->kinetic_temperature[ct] =
                        consts->TK_nofluct *
                        (1.0 + consts->adia_TK_term * perturbed_field->density[ct]);
                }
            }
        }
    }
    return global_xH;
}

// TODO: SPEED TEST THE FOLLOWING ORDERS:
//  (copy,copy,copy....) (filter,filter,filter,...) (transform,transform,...)
//  (copy,filter,transform), (copy,filter,transform), (copy,filter,transform)...
//   if the first is faster, consider reordering prepare_filter_grids() in the same way
//   if the second is faster, make a function to do this for one grid
void copy_filter_transform(struct FilteredGrids *fg_struct, struct IonBoxConstants *consts,
                           struct RadiusSpec rspec) {
    int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                      HII_D_PARA};

    memcpy(fg_struct->deltax_filtered, fg_struct->deltax_unfiltered,
           sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
    if (astro_options_global->USE_TS_FLUCT) {
        memcpy(fg_struct->xe_filtered, fg_struct->xe_unfiltered,
               sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
    }
    if (consts->filter_recombinations) {
        memcpy(fg_struct->N_rec_filtered, fg_struct->N_rec_unfiltered,
               sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
    }
    if (consts->lagrangian_source_grids) {
        memcpy(fg_struct->stars_filtered, fg_struct->stars_unfiltered,
               sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        if (uses_recombination(astro_options_global->RECOMB_MODEL)) {
            memcpy(fg_struct->sfr_filtered, fg_struct->sfr_unfiltered,
                   sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        }
    } else {
        if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
            memcpy(fg_struct->log10_mturn_acg_grid_filtered,
                   fg_struct->log10_mturn_acg_grid_unfiltered,
                   sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        }
        if (astro_options_global->USE_MCGS) {
            memcpy(fg_struct->prev_deltax_filtered, fg_struct->prev_deltax_unfiltered,
                   sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
            memcpy(fg_struct->log10_mturn_mcg_grid_filtered,
                   fg_struct->log10_mturn_mcg_grid_unfiltered,
                   sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        }
    }

    if (rspec.R_index > 0) {
        double R = rspec.R;
        filter_box(fg_struct->deltax_filtered, box_dim, consts->hii_filter, R, 0., 0.);
        if (astro_options_global->USE_TS_FLUCT) {
            filter_box(fg_struct->xe_filtered, box_dim, consts->hii_filter, R, 0., 0.);
        }
        if (consts->filter_recombinations) {
            filter_box(fg_struct->N_rec_filtered, box_dim, consts->hii_filter, R, 0., 0.);
        }
        if (consts->lagrangian_source_grids) {
            int filter_hf =
                astro_options_global->USE_EXP_FILTER ? FILTER_EXP_MFP : consts->hii_filter;
            filter_box(fg_struct->stars_filtered, box_dim, filter_hf, R, consts->mfp_meandens, 0.);
            if (uses_recombination(astro_options_global->RECOMB_MODEL)) {
                filter_box(fg_struct->sfr_filtered, box_dim, filter_hf, R, consts->mfp_meandens,
                           0.);
            }
        } else {
            if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
                filter_box(fg_struct->log10_mturn_acg_grid_filtered, box_dim, consts->hii_filter, R,
                           0., 0.);
            }
            if (astro_options_global->USE_MCGS) {
                filter_box(fg_struct->prev_deltax_filtered, box_dim, consts->hii_filter, R, 0., 0.);
                filter_box(fg_struct->log10_mturn_mcg_grid_filtered, box_dim, consts->hii_filter, R,
                           0., 0.);
            }
        }
    }

    // Perform FFTs
    dft_c2r_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                 HII_D_PARA, simulation_options_global->N_THREADS, fg_struct->deltax_filtered);
    if (consts->lagrangian_source_grids) {
        dft_c2r_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                     HII_D_PARA, simulation_options_global->N_THREADS, fg_struct->stars_filtered);
        if (uses_recombination(astro_options_global->RECOMB_MODEL)) {
            dft_c2r_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                         HII_D_PARA, simulation_options_global->N_THREADS, fg_struct->sfr_filtered);
        }
    } else {
        if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
            dft_c2r_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                         HII_D_PARA, simulation_options_global->N_THREADS,
                         fg_struct->log10_mturn_acg_grid_filtered);
        }
        if (astro_options_global->USE_MCGS) {
            dft_c2r_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                         HII_D_PARA, simulation_options_global->N_THREADS,
                         fg_struct->prev_deltax_filtered);
            dft_c2r_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                         HII_D_PARA, simulation_options_global->N_THREADS,
                         fg_struct->log10_mturn_mcg_grid_filtered);
        }
    }
    if (astro_options_global->USE_TS_FLUCT) {
        dft_c2r_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                     HII_D_PARA, simulation_options_global->N_THREADS, fg_struct->xe_filtered);
    }
    if (consts->filter_recombinations) {
        dft_c2r_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                     HII_D_PARA, simulation_options_global->N_THREADS, fg_struct->N_rec_filtered);
    }
}

// After filtering the grids, we need to clip them to physical values and take the extrema for some
// interpolation tables
void clip_and_get_extrema(fftwf_complex *grid, double lower_limit, double upper_limit,
                          double *grid_min, double *grid_max) {
    double min_buf, max_buf;
    // setting the extrema to the first cell to guarantee it's in the range
    min_buf = *((float *)grid);
    max_buf = *((float *)grid);

    int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                      HII_D_PARA};
#pragma omp parallel num_threads(simulation_options_global->N_THREADS)
    {
        int x, y, z;
        float curr;
        index_huge index;
#pragma omp for reduction(max : max_buf) reduction(min : min_buf)
        for (x = 0; x < simulation_options_global->HII_DIM; x++) {
            for (y = 0; y < simulation_options_global->HII_DIM; y++) {
                for (z = 0; z < HII_D_PARA; z++) {
                    index = grid_index_fftw_r(x, y, z, box_dim);
                    // delta cannot be less than -1
                    curr = *((float *)grid + index);
                    *((float *)grid + index) = fmaxf(fmin(curr, upper_limit), lower_limit);

                    if (curr < min_buf) min_buf = curr;
                    if (curr > max_buf) max_buf = curr;
                }
            }
        }
    }
    *grid_min = min_buf;
    *grid_max = max_buf;
}

// TODO: maybe put the grid clipping outside this function
void setup_integration_tables(struct FilteredGrids *fg_struct, struct IonBoxConstants *consts,
                              struct RadiusSpec rspec, bool need_prev) {
    double min_density, max_density, prev_min_density = 0., prev_max_density = 0.;
    double null_min = 0., null_max = 0;
    ScalingConstants *sc_ptr = &(consts->scale_consts);

    // TODO: instead of putting a random upper limit, put a proper flag for switching of one/both
    // sides of the clipping
    clip_and_get_extrema(fg_struct->deltax_filtered, -1, 1e6, &min_density, &max_density);
    min_density -= 0.001;
    max_density += 0.001;

    if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
        clip_and_get_extrema(fg_struct->log10_mturn_acg_grid_filtered, 0., LOG10_MTURN_MAX,
                             &null_min, &null_max);
    }
    if (astro_options_global->USE_MCGS) {
        // do the same for prev
        clip_and_get_extrema(fg_struct->prev_deltax_filtered, -1, 1e6, &prev_min_density,
                             &prev_max_density);
        clip_and_get_extrema(fg_struct->log10_mturn_mcg_grid_filtered, 0., LOG10_MTURN_MAX,
                             &null_min, &null_max);
    }

    LOG_SUPER_DEBUG("Tb limits d (%.2e,%.2e), m (%.2e,%.2e)", min_density, max_density,
                    consts->M_min, rspec.M_max_R);
    if (astro_options_global->INTEGRATION_METHOD_ACGS == INTEGRATION_METHOD_GAUSS_LEGENDRE ||
        (astro_options_global->USE_MCGS &&
         astro_options_global->INTEGRATION_METHOD_MCGS == INTEGRATION_METHOD_GAUSS_LEGENDRE))
        initialise_GL(consts->lnMmin, rspec.ln_M_max_R);
    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        // Buffers to avoid both zero bin widths and max cell segfault in 2D interptables
        prev_min_density -= 0.001;
        prev_max_density += 0.001;

        // current redshift tables (automatically handles minihalo case)
        initialize_nion_conditional_tables(consts->redshift, min_density, max_density,
                                           consts->M_min, rspec.M_max_R, rspec.M_max_R, sc_ptr,
                                           false);

        // previous redshift tables if needed
        if (need_prev && astro_options_global->USE_MCGS) {
            // NOTE: we intentionally use the lower turnovers at this redshift, but should we be
            // doing the same for the upper turnover?
            initialize_nion_conditional_tables(consts->prev_redshift, prev_min_density,
                                               prev_max_density, consts->M_min, rspec.M_max_R,
                                               rspec.M_max_R, sc_ptr, true);
        }
    }
}

// TODO: We should speed test different configurations, separating grids, parallel sections etc.
//   See the note above copy_filter_transform() for the general idea
//   If we separate by grid we can reuse the clipping function above
void calculate_conditional_nion(IonizedBox *box, IonizedBox *previous_ionize_box,
                                struct FilteredGrids *fg_struct, struct IonBoxConstants *consts,
                                struct RadiusSpec *rspec) {
    double nion_total_acg = 0., nion_total_mcg = 0.;
    // TODO: make proper error tracking through the parallel region
    bool error_flag;
    ScalingConstants *sc_ptr = &(consts->scale_consts);

    int fc_r_idx;
    fc_r_idx = consts->need_mcgs_nion ? rspec->R_index : 0;
    int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                      HII_D_PARA};
#pragma omp parallel num_threads(simulation_options_global->N_THREADS)
    {
        int x, y, z;
        double curr_dens;
        double nion_conditional_acg, nion_conditional_mcg;
        double log10_mturn_acg, log10_mturn_mcg;
        double prev_dens = 0, prev_nion_conditional_acg = 0., prev_nion_conditional_mcg = 0.;
        log10_mturn_acg = log10(
            consts->scale_consts.mturn_acg_homogeneous);  // used if we don't apply inhomogeneous
                                                          // reionization feedback on ACGS
        index_huge index_r, index_f;
#pragma omp for reduction(+ : nion_total_acg, nion_total_mcg)
        for (x = 0; x < box_dim[0]; x++) {
            for (y = 0; y < box_dim[1]; y++) {
                for (z = 0; z < box_dim[2]; z++) {
                    index_f = grid_index_fftw_r(x, y, z, box_dim);
                    index_r = grid_index_general(x, y, z, box_dim);
                    // clip the filtered grids to physical values
                    //  delta cannot be less than -1
                    *((float *)fg_struct->deltax_filtered + index_f) = fmaxf(
                        *((float *)fg_struct->deltax_filtered + index_f), -1. + FRACT_FLOAT_ERR);

                    // <N_rec> cannot be less than zero
                    if (consts->filter_recombinations) {
                        *((float *)fg_struct->N_rec_filtered + index_f) =
                            fmaxf(*((float *)fg_struct->N_rec_filtered + index_f), 0.0);
                    }

                    // x_e has to be between zero and unity
                    if (astro_options_global->USE_TS_FLUCT) {
                        *((float *)fg_struct->xe_filtered + index_f) =
                            fmaxf(*((float *)fg_struct->xe_filtered + index_f), 0.);
                        *((float *)fg_struct->xe_filtered + index_f) =
                            fminf(*((float *)fg_struct->xe_filtered + index_f), 0.999);
                    }

                    // stellar mass & sfr cannot be less than zero
                    if (consts->lagrangian_source_grids) {
                        *((float *)fg_struct->stars_filtered + index_f) =
                            fmaxf(*((float *)fg_struct->stars_filtered + index_f), 0.0);
                        if (uses_recombination(astro_options_global->RECOMB_MODEL)) {
                            *((float *)fg_struct->sfr_filtered + index_f) =
                                fmaxf(*((float *)fg_struct->sfr_filtered + index_f), 0.0);
                        }

                        // Ionising photon output
                        nion_conditional_acg = *((float *)fg_struct->stars_filtered + index_f);
                        // Minihalos are taken care of already
                        nion_conditional_mcg = 0.;
                        // The smoothing done with minihalos corrects for sudden changes in M_crit
                        // Nion_smoothed(z,Mcrit) = Nion(z,Mcrit) + (Nion(z_prev,Mcrit_prev) -
                        // Nion(z_prev,Mcrit))
                        prev_nion_conditional_acg = 0.;
                        prev_nion_conditional_mcg = 0.;
                    } else {
                        curr_dens = *((float *)fg_struct->deltax_filtered + index_f);
                        if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
                            log10_mturn_acg =
                                *((float *)fg_struct->log10_mturn_acg_grid_filtered + index_f);
                        }
                        if (astro_options_global->USE_MCGS) {
                            log10_mturn_mcg =
                                *((float *)fg_struct->log10_mturn_mcg_grid_filtered + index_f);

                            nion_conditional_mcg = evaluate_nion_conditional_mcg(
                                curr_dens, log10_mturn_acg, log10_mturn_mcg, consts->growth_factor,
                                consts->M_min, rspec->M_max_R, rspec->M_max_R, rspec->sigma_maxmass,
                                sc_ptr, false);

                            if (previous_ionize_box->nion_unconditional_mcg +
                                    previous_ionize_box->nion_unconditional_acg >
                                1e-4) {
                                prev_dens = *((float *)fg_struct->prev_deltax_filtered + index_f);
                                prev_nion_conditional_acg = evaluate_nion_conditional_acg(
                                    prev_dens, log10_mturn_acg, consts->prev_growth_factor,
                                    consts->M_min, rspec->M_max_R, rspec->M_max_R,
                                    rspec->sigma_maxmass, sc_ptr, true);
                                prev_nion_conditional_mcg = evaluate_nion_conditional_mcg(
                                    prev_dens, log10_mturn_acg, log10_mturn_mcg,
                                    consts->prev_growth_factor, consts->M_min, rspec->M_max_R,
                                    rspec->M_max_R, rspec->sigma_maxmass, sc_ptr, true);
                            } else {
                                prev_nion_conditional_acg = 0.;
                                prev_nion_conditional_mcg = 0.;
                            }
                        }
                        nion_conditional_acg = evaluate_nion_conditional_acg(
                            curr_dens, log10_mturn_acg, consts->growth_factor, consts->M_min,
                            rspec->M_max_R, rspec->M_max_R, rspec->sigma_maxmass, sc_ptr, false);
                    }
                    // save the value of the conditional N_ion
                    // TODO: each of these grids are clipped before filtering, after filtering,
                    //  after the N_ion integration, and after trapezoidal integration here
                    //  we should figure which of these clips are necessary/useful
                    if (consts->need_mcgs_nion) {
                        if (nion_conditional_acg > consts->nion_prefactor_acg)
                            nion_conditional_acg = consts->nion_prefactor_acg;
                        if (nion_conditional_acg < 0.) nion_conditional_acg = 1e-40;
                        if (prev_nion_conditional_acg > consts->nion_prefactor_acg)
                            prev_nion_conditional_acg = consts->nion_prefactor_acg;
                        if (prev_nion_conditional_acg < 0.) prev_nion_conditional_acg = 1e-40;
                        box->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                           index_r] =
                            previous_ionize_box
                                ->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                                index_r] +
                            nion_conditional_acg - prev_nion_conditional_acg;

                        if (box->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r] >
                            consts->nion_prefactor_acg)
                            box->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r] =
                                consts->nion_prefactor_acg;
                        nion_total_acg +=
                            box->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r];
                        if (isfinite(nion_total_acg) == 0) {
                            LOG_ERROR(
                                "N_ion_acg is either infinite or NaN! %d %g (%d,%d,%d)?: dens %g, "
                                "prev %g",
                                rspec->R_index, rspec->R, x, y, z, curr_dens, prev_dens);
                            LOG_ERROR(
                                "prev box %g intgrl %g curr %g --> %g l10mturn %g (%g)",
                                previous_ionize_box
                                    ->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                                    index_r],
                                prev_nion_conditional_acg, nion_conditional_acg,
                                box->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                                   index_r],
                                log10_mturn_acg,
                                *((float *)fg_struct->log10_mturn_mcg_grid_filtered + index_f));
                        }

                        if (nion_conditional_mcg > consts->nion_prefactor_mcg)
                            nion_conditional_mcg = consts->nion_prefactor_mcg;
                        if (nion_conditional_mcg < 0.) nion_conditional_mcg = 1e-40;
                        if (prev_nion_conditional_mcg > consts->nion_prefactor_mcg)
                            prev_nion_conditional_mcg = consts->nion_prefactor_mcg;
                        if (prev_nion_conditional_mcg < 0.) prev_nion_conditional_mcg = 1e-40;
                        // TODO: this formatting is awful, try separating the clipping/errors
                        //  into its own loop
                        box->nion_conditional_filtered_mcg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                           index_r] =
                            previous_ionize_box
                                ->nion_conditional_filtered_mcg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                                index_r] +
                            nion_conditional_mcg - prev_nion_conditional_mcg;

                        if (box->nion_conditional_filtered_mcg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r] >
                            consts->nion_prefactor_mcg)
                            box->nion_conditional_filtered_mcg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r] =
                                consts->nion_prefactor_mcg;
                        nion_total_mcg +=
                            box->nion_conditional_filtered_mcg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r];
                        if (isfinite(nion_total_mcg) == 0) {
                            LOG_ERROR(
                                "N_ion_mcg is either infinite or NaN %d R=%g (%d,%d,%d)?: dens "
                                "%g, prev %g",
                                rspec->R_index, rspec->R, x, y, z, curr_dens, prev_dens);
                            LOG_ERROR(
                                "prev box %g intgrl %g curr int %g --> %g  l10mturn %g (%g)",
                                previous_ionize_box
                                    ->nion_conditional_filtered_mcg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                                    index_r],
                                prev_nion_conditional_mcg, nion_conditional_mcg,
                                box->nion_conditional_filtered_mcg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                                   index_r],
                                log10_mturn_mcg,
                                *((float *)fg_struct->log10_mturn_mcg_grid_filtered + index_f));
                            Throw(InfinityorNaNError);
                        }
                    } else {
                        if (!consts->lagrangian_source_grids) {
                            box->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r] = nion_conditional_acg;
                        }
                        nion_total_acg += nion_conditional_acg;
                    }
                }
            }
        }
    }  //  end loop through conditional N_ion box
    rspec->nion_conditional_ave_acg = nion_total_acg / HII_TOT_NUM_PIXELS;
    rspec->nion_conditional_ave_mcg = nion_total_mcg / HII_TOT_NUM_PIXELS;
}

int setup_radii(struct RadiusSpec **rspec_array, struct IonBoxConstants *consts) {
    double maximum_radius = fmin(astro_params_global->R_BUBBLE_MAX,
                                 physconst.l_factor * simulation_options_global->BOX_LEN);

    double cell_length_factor = physconst.l_factor;
    // TODO: figure out why this is used in such a specific case
    if (consts->lagrangian_source_grids && !astro_options_global->IONISE_ENTIRE_SPHERE &&
        (consts->pixel_length < 1))
        cell_length_factor = 1.;

    double minimum_radius =
        fmax(astro_params_global->R_BUBBLE_MIN, cell_length_factor * consts->pixel_length);

    // minimum number such that min_R*delta^N > max_R
    int n_radii =
        (int)(log(maximum_radius / minimum_radius) / log(astro_params_global->DELTA_R_HII_FACTOR) +
              1);
    *rspec_array = malloc(sizeof(**rspec_array) * n_radii);

    // We want the following behaviour from our radius Values:
    //   The smallest radius is the cell size or global min
    //   The largest radius is the box size of global max
    //   Each step is set by multiplying by the same factor
    // This is not possible for most sets of these three parameters
    //   so we let the first step (largest -> second largest) be different,
    //   finding the other radii by stepping *up* from the minimum
    int i;
    for (i = 0; i < n_radii; i++) {
        (*rspec_array)[i].R_index = i;
        (*rspec_array)[i].R = minimum_radius * pow(astro_params_global->DELTA_R_HII_FACTOR, i);
        // TODO: is this necessary? prevents the last step being small, but could hide some
        //  unexpected behaviour/bugs if it finishes earlier than n_radii-2
        if ((*rspec_array)[i].R > maximum_radius - FRACT_FLOAT_ERR) {
            (*rspec_array)[i].R = maximum_radius;
            n_radii = i + 1;  // also ends the loop after this iteration
        }
        (*rspec_array)[i].M_max_R = RtoM((*rspec_array)[i].R);
        (*rspec_array)[i].ln_M_max_R = log((*rspec_array)[i].M_max_R);
        (*rspec_array)[i].sigma_maxmass = sigma_z0((*rspec_array)[i].M_max_R);
    }
    LOG_DEBUG("set max radius: %f", (*rspec_array)[n_radii - 1].R);
    return n_radii;
}

void find_ionised_regions(IonizedBox *box, IonizedBox *previous_ionize_box,
                          PerturbedField *perturbed_field, TsBox *spin_temp,
                          struct RadiusSpec rspec, struct IonBoxConstants *consts,
                          struct FilteredGrids *fg_struct, double nion_limit_acg,
                          double nion_limit_mcg) {
    double mean_fix_term_acg = 1.;
    double mean_fix_term_mcg = 1.;
    int fc_r_idx;
    fc_r_idx = consts->need_mcgs_nion ? rspec.R_index : 0;

    LOG_SUPER_DEBUG(
        "Unconditional N_ion ACG (MCG) %.3e (%.3e) box mean N_ion %.3e (%.3e) ratio %.3e (%.3e)",
        box->nion_unconditional_acg, box->nion_unconditional_mcg, rspec.nion_conditional_ave_acg,
        rspec.nion_conditional_ave_mcg,
        box->nion_unconditional_acg / rspec.nion_conditional_ave_acg,
        box->nion_unconditional_mcg / rspec.nion_conditional_ave_mcg);
    if (consts->fix_mean) {
        mean_fix_term_acg = box->nion_unconditional_acg / rspec.nion_conditional_ave_acg;
        if (astro_options_global->USE_MCGS) {
            mean_fix_term_mcg = box->nion_unconditional_mcg / rspec.nion_conditional_ave_mcg;
        }
    }
    int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                      HII_D_PARA};

#pragma omp parallel num_threads(simulation_options_global->N_THREADS)
    {
        int x, y, z;
        double curr_dens, curr_nion_acg, curr_nion_mcg;
        double rec, xHII_from_xrays, res_xH;
        index_huge index_r, index_f, index_rec;
#pragma omp for
        for (x = 0; x < box_dim[0]; x++) {
            for (y = 0; y < box_dim[1]; y++) {
                for (z = 0; z < box_dim[2]; z++) {
                    index_r = grid_index_general(x, y, z, box_dim);
                    index_f = grid_index_fftw_r(x, y, z, box_dim);
                    // Use unfiltered density for CELL_RECOMB case, since "nion" represents
                    // photons
                    //   reaching the central cell rather than photons in the entire sphere
                    // If we don't filter on the last step, might as well use the original field to
                    // prevent aliasing?
                    if (rspec.R_index == 0)
                        curr_dens = perturbed_field->density[index_r] *
                                    consts->photoncons_adjustment_factor;
                    else
                        curr_dens = *((float *)fg_struct->deltax_filtered + index_f);

                    if (consts->lagrangian_source_grids) {
                        curr_nion_acg = *((float *)fg_struct->stars_filtered + index_f);
                    } else {
                        curr_nion_acg =
                            box->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r];
                    }
                    curr_nion_acg = mean_fix_term_acg * curr_nion_acg;

                    // Since the emissivity fields give ionising photon output, this term accounts
                    // for the local density of absorbers
                    //   We have separated the source/absorber filtering in the halo model so this
                    //   is necessary
                    if (consts->lagrangian_source_grids) curr_nion_acg *= 1 / (1 + curr_dens);

                    // MCGs are already included in the halo model
                    curr_nion_mcg = 0.;
                    if (consts->need_mcgs_nion) {
                        curr_nion_mcg =
                            box->nion_conditional_filtered_mcg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r];
                        curr_nion_mcg = mean_fix_term_mcg * curr_nion_mcg;
                    }

                    if (consts->mass_dep_zeta) {
                        if (curr_nion_acg < nion_limit_acg) curr_nion_acg = nion_limit_acg;
                        if (astro_options_global->USE_MCGS) {
                            if (curr_nion_mcg < nion_limit_mcg) curr_nion_mcg = nion_limit_mcg;
                        }
                    }

                    if (uses_recombination(astro_options_global->RECOMB_MODEL)) {
                        // number of recombinations per mean baryon
                        if (astro_options_global->CELL_RECOMB) {
                            index_rec =
                                (astro_options_global->RECOMB_MODEL == RECOMB_MODEL_INHOMOGENEOUS)
                                    ? index_r
                                    : 0;
                            rec = previous_ionize_box->cumulative_recombinations[index_rec];
                        } else
                            rec = (*((float *)fg_struct->N_rec_filtered + index_f));

                        // number of recombinations per baryon inside cell/filter
                        rec /= (1. + curr_dens);
                    } else {
                        rec = 0.;
                    }

                    // adjust the denominator of the collapse fraction for the residual electron
                    // fraction in the neutral medium
                    if (astro_options_global->USE_TS_FLUCT) {
                        xHII_from_xrays = *((float *)fg_struct->xe_filtered + index_f);
                    } else {
                        xHII_from_xrays = 0.;
                    }

#if LOG_LEVEL >= SUPER_DEBUG_LEVEL
                    if (x + y + z == 0) {
                        LOG_SUPER_DEBUG(
                            "Cell 0: R=%.1f | d %.4e | N_ion %.4e (%.4e) | rec %.4e | X %.4e",
                            rspec.R, curr_dens, curr_nion_acg, curr_nion_mcg, rec, xHII_from_xrays);
                    }
#endif

                    // check if fully ionized!
                    if ((curr_nion_acg + curr_nion_mcg >
                         (1. - xHII_from_xrays) * (1.0 + rec))) {  // IONIZED!!
                        // if this is the first crossing of the ionization barrier for this cell
                        // (largest R), record the gamma this assumes photon-starved growth of HII
                        // regions...  breaks down post EoR
                        if (uses_recombination(astro_options_global->RECOMB_MODEL) &&
                            (box->neutral_fraction[index_r] > FRACT_FLOAT_ERR)) {
                            if (consts->lagrangian_source_grids) {
                                box->ionisation_rate_G12[index_r] =
                                    rspec.R * consts->gamma_prefactor / (1 + curr_dens) *
                                    (*((float *)fg_struct->sfr_filtered + index_f));
                            } else {
                                box->ionisation_rate_G12[index_r] = rspec.R *
                                                                    consts->gamma_prefactor *
                                                                    (curr_nion_acg + curr_nion_mcg);
                            }
                            if (!matter_options_global->MINIMIZE_MEMORY) {
                                box->mean_free_path[index_r] = rspec.R;
                            }
                        }

                        // keep track of the first time this cell is ionized (earliest time)
                        if (previous_ionize_box->z_reion[index_r] < 0) {
                            box->z_reion[index_r] = consts->redshift;  // TODO: stored_redshift???
                        } else {
                            box->z_reion[index_r] = previous_ionize_box->z_reion[index_r];
                        }

                        // FLAG CELL(S) AS IONIZED
                        if (!astro_options_global->IONISE_ENTIRE_SPHERE)  // center method
                            box->neutral_fraction[index_r] = 0;
                        else  // sphere method
                            update_in_sphere(box->neutral_fraction,
                                             simulation_options_global->HII_DIM, HII_D_PARA,
                                             rspec.R / (simulation_options_global->BOX_LEN),
                                             x / (simulation_options_global->HII_DIM + 0.0),
                                             y / (simulation_options_global->HII_DIM + 0.0),
                                             z / (HII_D_PARA + 0.0));
                    }  // end ionized
                       // If not fully ionized, then assign partial ionizations
                    else if (rspec.R_index == 0 && (box->neutral_fraction[index_r] > TINY)) {
                        // NOTE: Previously there was an RNG model here which multiplied N_ion by a
                        // sampled
                        //   Poisson/<Poisson> term if 1/5 < M_coll / M_min < 5. This only ever
                        //   affected the old parametrisation due to the M_min term.

                        res_xH = 1. - curr_nion_acg - curr_nion_mcg;
                        // put the partial ionization here because we need to exclude
                        // xHII_from_xrays...
                        if (!matter_options_global->MINIMIZE_MEMORY) {
                            if (astro_options_global->USE_TS_FLUCT) {
                                box->kinetic_temperature[index_r] =
                                    ComputePartiallyIonizedTemperature(
                                        spin_temp->kinetic_temp_neutral[index_r], res_xH,
                                        consts->T_re);
                            } else {
                                box->kinetic_temperature[index_r] =
                                    ComputePartiallyIonizedTemperature(
                                        consts->TK_nofluct *
                                            (1 + consts->adia_TK_term *
                                                     perturbed_field->density[index_r]),
                                        res_xH, consts->T_re);
                            }
                        }
                        res_xH -= xHII_from_xrays;

                        // and make sure fraction doesn't blow up for underdense pixels
                        if (res_xH < 0)
                            res_xH = 0;
                        else if (res_xH > 1)
                            res_xH = 1;

                        box->neutral_fraction[index_r] = res_xH;

                    }  // end partial ionizations at last filtering step
                }  // k
            }  // j
        }  // i
    }
}

void set_ionized_temperatures(IonizedBox *box, PerturbedField *perturbed_field, TsBox *spin_temp,
                              struct IonBoxConstants *consts) {
    int x, y, z;
    int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                      HII_D_PARA};

    index_huge idx;
#pragma omp parallel private(x, y, z, idx) num_threads(simulation_options_global -> N_THREADS)
    {
        float thistk;
#pragma omp for
        for (x = 0; x < simulation_options_global->HII_DIM; x++) {
            for (y = 0; y < simulation_options_global->HII_DIM; y++) {
                for (z = 0; z < HII_D_PARA; z++) {
                    idx = grid_index_general(x, y, z, box_dim);
                    if ((box->z_reion[idx] > 0) && (box->neutral_fraction[idx] < TINY)) {
                        box->kinetic_temperature[idx] = ComputeFullyIonizedTemperature(
                            box->z_reion[idx], consts->stored_redshift,
                            perturbed_field->density[idx], consts->T_re);
                        // Below sometimes (very rare though) can happen when the density drops too
                        // fast and to below T_HI
                        if (astro_options_global->USE_TS_FLUCT) {
                            if (box->kinetic_temperature[idx] <
                                spin_temp->kinetic_temp_neutral[idx])
                                box->kinetic_temperature[idx] =
                                    spin_temp->kinetic_temp_neutral[idx];
                        } else {
                            thistk = consts->TK_nofluct *
                                     (1 + consts->adia_TK_term * perturbed_field->density[idx]);
                            if (box->kinetic_temperature[idx] < thistk)
                                box->kinetic_temperature[idx] = thistk;
                        }
                    }
                }
            }
        }
    }

    for (x = 0; x < simulation_options_global->HII_DIM; x++) {
        for (y = 0; y < simulation_options_global->HII_DIM; y++) {
            for (z = 0; z < HII_D_PARA; z++) {
                idx = grid_index_general(x, y, z, box_dim);
                if (isfinite(box->kinetic_temperature[idx]) == 0) {
                    LOG_ERROR(
                        "Tk after fully ionization is either infinite or a Nan. Something has gone "
                        "wrong in the temperature calculation: z_re=%.4f, redshift=%.4f, "
                        "curr_dens=%.4e",
                        box->z_reion[idx], consts->stored_redshift, perturbed_field->density[idx]);
                    Throw(InfinityorNaNError);
                }
            }
        }
    }
}

void set_recombination_rates(IonizedBox *box, IonizedBox *previous_ionize_box,
                             PerturbedField *perturbed_field, struct IonBoxConstants *consts,
                             float global_xHI, float global_photionization_rate) {
    if (astro_options_global->RECOMB_MODEL == RECOMB_MODEL_HOMOGENEOUS) {
        // Homogeneous recombination rate
        double dNrec_global =
            splined_recombination_rate(consts->stored_redshift, global_photionization_rate) *
            consts->fabs_dtdz * consts->dz * (1. - global_xHI);
        double cumulative_recomb_global =
            previous_ionize_box->cumulative_recombinations[0] + dNrec_global;
        if (isfinite(cumulative_recomb_global) == 0) {
            LOG_ERROR(
                "RECOMB: non-finite cumulative recombinations: d %.4e | G12 %.4e | xH %.4e ==> "
                "dNrec %.4e Nrec_last (%.4e --> %.4e)",
                1., global_photionization_rate, global_xHI, dNrec_global,
                previous_ionize_box->cumulative_recombinations[0], cumulative_recomb_global);
            Throw(InfinityorNaNError);
        }
        box->cumulative_recombinations[0] = cumulative_recomb_global;
    } else if (astro_options_global->RECOMB_MODEL == RECOMB_MODEL_INHOMOGENEOUS) {
        // Inhomogeneous recombination rate
        bool finite_error = false;
        int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                          HII_D_PARA};
#pragma omp parallel num_threads(simulation_options_global->N_THREADS)
        {
            int x, y, z;
            double curr_dens, dNrec;
            double z_eff;
            index_huge idx;
#pragma omp for
            for (x = 0; x < simulation_options_global->HII_DIM; x++) {
                for (y = 0; y < simulation_options_global->HII_DIM; y++) {
                    for (z = 0; z < HII_D_PARA; z++) {
                        // use the original density and redshift for the snapshot (not the adjusted
                        // redshift) Only want to use the adjusted redshift for the ionisation field
                        // NOTE: but the structure field wasn't adjusted, this seems wrong
                        // curr_dens = 1.0 + (perturbed_field->density[idx]) /
                        // adjustment_factor;
                        idx = grid_index_general(x, y, z, box_dim);
                        curr_dens = 1.0 + (perturbed_field->density[idx]);
                        z_eff = pow(curr_dens, 1.0 / 3.0);
                        z_eff *= (1 + consts->stored_redshift);

                        dNrec =
                            splined_recombination_rate(z_eff - 1., box->ionisation_rate_G12[idx]) *
                            consts->fabs_dtdz * consts->dz * (1. - box->neutral_fraction[idx]);

                        if (isfinite(dNrec) == 0) {
                            finite_error = true;
                            LOG_ERROR(
                                "RECOMB: non-finite cell (%d,%d,%d): d %.4e | G12 %.4e | xH %.4e "
                                "==> "
                                "dNrec %.4e Nrec_last (%.4e --> %.4e)",
                                x, y, z, curr_dens, box->ionisation_rate_G12[idx],
                                box->neutral_fraction[idx], dNrec,
                                previous_ionize_box->cumulative_recombinations[idx],
                                box->cumulative_recombinations[idx]);
                        }

                        box->cumulative_recombinations[idx] =
                            previous_ionize_box->cumulative_recombinations[idx] + dNrec;

#if LOG_LEVEL >= SUPER_DEBUG_LEVEL
                        if (x + y + z == 0) {
                            LOG_SUPER_DEBUG(
                                "Cell 0: d %.4e | G12 %.4e | xH %.4e ==> dNrec %.4e Nrec (%.4e --> "
                                "%.4e)",
                                curr_dens, box->ionisation_rate_G12[idx],
                                box->neutral_fraction[idx], dNrec,
                                previous_ionize_box->cumulative_recombinations[idx],
                                box->cumulative_recombinations[idx]);
                        }
#endif
                    }
                }
            }
        }

        if (finite_error) {
            LOG_ERROR("Recombinations have returned either an infinite or NaN value.");
            Throw(InfinityorNaNError);
        }
    }
}

int ComputeIonizedBox(float redshift, float prev_redshift, PerturbedField *perturbed_field,
                      PerturbedField *previous_perturbed_field, IonizedBox *previous_ionize_box,
                      TsBox *spin_temp, EmissivityFields *emissivity_fields,
                      InitialConditions *ini_boxes, IonizedBox *box) {
    int status;
    P21CudaIonCtx *cuda_ctx = NULL;
    struct RadiusSpec *radii_spec = NULL;

    Try {  // This Try brackets the whole function, so we don't indent.
        LOG_DEBUG("input values:");
        LOG_DEBUG("redshift=%f, prev_redshift=%f", redshift, prev_redshift);
#if LOG_LEVEL >= DEBUG_LEVEL
        writeSimulationOptions(simulation_options_global);
        writeMatterOptions(matter_options_global);
        writeCosmoParams(cosmo_params_global);
        writeAstroParams(astro_params_global);
        writeAstroOptions(astro_options_global);
#endif

        // Makes the parameter structs visible to a variety of functions/macros
        // Do each time to avoid Python garbage collection issues
        omp_set_num_threads(simulation_options_global->N_THREADS);

        index_huge ct;

        double global_xH;

        struct IonBoxConstants ionbox_constants;
        set_ionbox_constants(redshift, prev_redshift, &ionbox_constants);

        // Modify the current sampled redshift to a redshift which matches the expected filling
        // factor given our astrophysical parameterisation. This is the photon non-conservation
        // correction
        float absolute_delta_z = 0.;
        float redshift_pc, stored_redshift_pc;
        if (astro_options_global->PHOTON_CONS_TYPE == PHOTON_CONS_Z) {
            redshift_pc = redshift;
            adjust_redshifts_for_photoncons(simulation_options_global->ZPRIME_STEP_FACTOR,
                                            &redshift_pc, &stored_redshift_pc, &absolute_delta_z);
            ionbox_constants.redshift = redshift_pc;
            ionbox_constants.stored_redshift = stored_redshift_pc;
            ionbox_constants.photoncons_adjustment_factor =
                dicke(redshift_pc) / dicke(stored_redshift_pc);
            // TODO: if we want this to work with minihalos we need to change prev_redshift too
            LOG_DEBUG("PhotonCons data:");
            LOG_DEBUG("original redshift=%f, updated redshift=%f delta-z = %f", stored_redshift_pc,
                      redshift_pc, absolute_delta_z);
            if (isfinite(redshift_pc) == 0 || isfinite(absolute_delta_z) == 0) {
                LOG_ERROR("Updated photon non-conservation redshift is either infinite or NaN!");
                LOG_ERROR(
                    "This can sometimes occur when reionisation stalls (i.e. extremely low"
                    "F_ESC or F_STAR or not enough sources)");
                Throw(PhotonConsError);
            }
        }
        /////////////////////////////////   BEGIN INITIALIZATION //////////////////////////////////

        int n_radii;
        n_radii = setup_radii(&radii_spec, &ionbox_constants);

#ifdef USE_CUDA
        if (p21_cuda_get_enabled() && (simulation_options_global->HII_DIM > 1) &&
            (ionbox_constants.lagrangian_source_grids ||
             uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES))) {
            P21IonBoxParams cuda_params;
            memset(&cuda_params, 0, sizeof(cuda_params));
            cuda_params.redshift = ionbox_constants.redshift;
            cuda_params.stored_redshift = ionbox_constants.stored_redshift;
            cuda_params.prev_redshift = ionbox_constants.prev_redshift;
            cuda_params.growth_factor = ionbox_constants.growth_factor;
            cuda_params.prev_growth_factor = ionbox_constants.prev_growth_factor;
            cuda_params.photoncons_adjustment_factor =
                ionbox_constants.photoncons_adjustment_factor;
            cuda_params.dz = ionbox_constants.dz;
            cuda_params.fabs_dtdz = ionbox_constants.fabs_dtdz;
            cuda_params.fix_mean = ionbox_constants.fix_mean ? 1 : 0;
            cuda_params.mass_dep_zeta = ionbox_constants.mass_dep_zeta ? 1 : 0;
            cuda_params.filter_recombinations = ionbox_constants.filter_recombinations ? 1 : 0;
            cuda_params.lagrangian_source_grids = ionbox_constants.lagrangian_source_grids ? 1 : 0;
            cuda_params.need_mcgs_nion = ionbox_constants.need_mcgs_nion ? 1 : 0;
            cuda_params.hii_filter = ionbox_constants.hii_filter;
            cuda_params.T_re = ionbox_constants.T_re;
            cuda_params.mfp_meandens = ionbox_constants.mfp_meandens;
            cuda_params.gamma_prefactor = ionbox_constants.gamma_prefactor;
            cuda_params.nion_prefactor_acg = ionbox_constants.nion_prefactor_acg;
            cuda_params.nion_prefactor_mcg = ionbox_constants.nion_prefactor_mcg;
            cuda_params.TK_nofluct = ionbox_constants.TK_nofluct;
            cuda_params.adia_TK_term = ionbox_constants.adia_TK_term;
            cuda_params.M_min = ionbox_constants.M_min;
            cuda_params.vcb_const = ionbox_constants.scale_consts.vcb_const;
            cuda_params.mturn_acg_homogeneous = ionbox_constants.scale_consts.mturn_acg_homogeneous;
            cuda_params.atomic_cooling_threshold =
                ionbox_constants.scale_consts.atomic_cooling_threshold;

            cuda_ctx =
                p21_cuda_ion_begin(&cuda_params, n_radii, perturbed_field, previous_perturbed_field,
                                   previous_ionize_box, spin_temp, emissivity_fields, ini_boxes);
            if (cuda_ctx != NULL) {
                if (prev_redshift < 1 && astro_options_global->USE_MCGS) {
                    previous_ionize_box->nion_unconditional_acg = 0.0;
                    previous_ionize_box->nion_unconditional_mcg = 0.0;
                }

                double mturn_acg_avg = 0., mturn_mcg_avg = 0.;
                if (ionbox_constants.lagrangian_source_grids) {
                    box->log10_mturn_ave_acg = emissivity_fields->log10_mturn_acg_ave;
                    box->log10_mturn_ave_mcg = emissivity_fields->log10_mturn_mcg_ave;
                    mturn_acg_avg = pow(10., emissivity_fields->log10_mturn_acg_ave);
                    mturn_mcg_avg = pow(10., emissivity_fields->log10_mturn_mcg_ave);
                } else if (ionbox_constants.mass_dep_zeta) {
                    int mstat =
                        p21_cuda_ion_calc_mcrit(cuda_ctx, &cuda_params, &(box->log10_mturn_ave_acg),
                                                &(box->log10_mturn_ave_mcg));
                    if (mstat != 0) Throw(mstat > 0 ? mstat : MemoryAllocError);
                    mturn_acg_avg = pow(10., box->log10_mturn_ave_acg);
                    mturn_mcg_avg = pow(10., box->log10_mturn_ave_mcg);
                } else {
                    mturn_acg_avg = ionbox_constants.M_min;
                    box->log10_mturn_ave_acg = log10(ionbox_constants.M_min);
                    box->log10_mturn_ave_mcg = 0.0;
                }

                global_xH = 0.0;
                if (astro_options_global->INTEGRATION_METHOD_ACGS ==
                        INTEGRATION_METHOD_GAUSS_LEGENDRE ||
                    (astro_options_global->USE_MCGS &&
                     astro_options_global->INTEGRATION_METHOD_MCGS ==
                         INTEGRATION_METHOD_GAUSS_LEGENDRE)) {
                    initialise_GL(ionbox_constants.lnMmin, ionbox_constants.lnMmax_gl);
                }

                double nion_limit_acg = 0., nion_limit_mcg = 0.;
                set_unconditional_nion(&ionbox_constants, previous_ionize_box, box, mturn_acg_avg,
                                       mturn_mcg_avg, &nion_limit_acg, &nion_limit_mcg);
                double unconditional_nion =
                    box->nion_unconditional_acg + box->nion_unconditional_mcg;

                if (unconditional_nion < HII_ROUND_ERR) {
                    double xion_rf = astro_options_global->USE_TS_FLUCT
                                         ? 0.0
                                         : xion_RECFAST(ionbox_constants.redshift, 0);
                    int nstat = p21_cuda_ion_set_fully_neutral(cuda_ctx, &cuda_params, xion_rf, box,
                                                               &global_xH);
                    if (nstat != 0) Throw(nstat > 0 ? nstat : MemoryAllocError);
                } else {
                    int r2c_stat = p21_cuda_ion_prepare_r2c(cuda_ctx, &cuda_params);
                    if (r2c_stat != 0) Throw(r2c_stat > 0 ? r2c_stat : MemoryAllocError);

                    P21IonRadiusSpec cuda_radius;
                    memset(&cuda_radius, 0, sizeof(cuda_radius));
                    int R_ct;
                    float prev_homo_nrec =
                        (astro_options_global->RECOMB_MODEL == RECOMB_MODEL_HOMOGENEOUS &&
                         prev_redshift >= 1)
                            ? previous_ionize_box->cumulative_recombinations[0]
                            : 0.0f;

                    for (R_ct = n_radii; R_ct--;) {
                        struct RadiusSpec curr_radius = radii_spec[R_ct];
                        if (ionbox_constants.M_min > RtoM(curr_radius.R)) {
                            LOG_DEBUG(
                                "Radius %.2e Mass %.2e smaller than minimum %.2e, stopping...",
                                radii_spec[R_ct].R, radii_spec[R_ct].M_max_R,
                                ionbox_constants.M_min);
                            break;
                        }
                        cuda_radius.R = curr_radius.R;
                        cuda_radius.M_max_R = curr_radius.M_max_R;
                        cuda_radius.ln_M_max_R = curr_radius.ln_M_max_R;
                        cuda_radius.sigma_maxmass = curr_radius.sigma_maxmass;
                        cuda_radius.R_index = curr_radius.R_index;
                        cuda_radius.nion_conditional_ave_acg = 0.;
                        cuda_radius.nion_conditional_ave_mcg = 0.;

                        double min_density = 0., max_density = 0.;
                        double prev_min_density = 0., prev_max_density = 0.;
                        int fstat = p21_cuda_ion_filter_and_extrema(
                            cuda_ctx, &cuda_params, &cuda_radius, &min_density, &max_density,
                            &prev_min_density, &prev_max_density);
                        if (fstat != 0) Throw(fstat > 0 ? fstat : MemoryAllocError);

                        bool need_prev_ion = astro_options_global->USE_MCGS &&
                                             (previous_ionize_box->nion_unconditional_mcg +
                                                  previous_ionize_box->nion_unconditional_acg >
                                              1e-4);

                        if (!ionbox_constants.lagrangian_source_grids) {
                            if (astro_options_global->INTEGRATION_METHOD_ACGS ==
                                    INTEGRATION_METHOD_GAUSS_LEGENDRE ||
                                (astro_options_global->USE_MCGS &&
                                 astro_options_global->INTEGRATION_METHOD_MCGS ==
                                     INTEGRATION_METHOD_GAUSS_LEGENDRE)) {
                                initialise_GL(ionbox_constants.lnMmin, curr_radius.ln_M_max_R);
                            }
                            initialize_nion_conditional_tables(
                                ionbox_constants.redshift, min_density, max_density,
                                ionbox_constants.M_min, curr_radius.M_max_R, curr_radius.M_max_R,
                                &(ionbox_constants.scale_consts), false);
                            if (need_prev_ion && astro_options_global->USE_MCGS) {
                                initialize_nion_conditional_tables(
                                    ionbox_constants.prev_redshift, prev_min_density,
                                    prev_max_density, ionbox_constants.M_min, curr_radius.M_max_R,
                                    curr_radius.M_max_R, &(ionbox_constants.scale_consts), true);
                            }
                        }

                        int cstat = p21_cuda_ion_calc_cond_nion(
                            cuda_ctx, &cuda_params, &cuda_radius, need_prev_ion ? 1 : 0);
                        if (cstat != 0) Throw(cstat > 0 ? cstat : MemoryAllocError);

                        if (ionbox_constants.mass_dep_zeta) {
                            if (cuda_radius.nion_conditional_ave_acg <= nion_limit_acg)
                                cuda_radius.nion_conditional_ave_acg = nion_limit_acg;
                            if (astro_options_global->USE_MCGS &&
                                cuda_radius.nion_conditional_ave_mcg <= nion_limit_mcg)
                                cuda_radius.nion_conditional_ave_mcg = nion_limit_mcg;
                        } else {
                            if (cuda_radius.nion_conditional_ave_acg <= FRACT_FLOAT_ERR)
                                cuda_radius.nion_conditional_ave_acg = FRACT_FLOAT_ERR;
                        }

                        int rstat = p21_cuda_ion_find_regions(
                            cuda_ctx, &cuda_params, &cuda_radius, box->nion_unconditional_acg,
                            box->nion_unconditional_mcg, nion_limit_acg, nion_limit_mcg,
                            prev_homo_nrec);
                        if (rstat != 0) Throw(rstat > 0 ? rstat : MemoryAllocError);
                    }

                    int tstat = p21_cuda_ion_set_ionized_temps(cuda_ctx, &cuda_params);
                    if (tstat != 0) Throw(tstat > 0 ? tstat : MemoryAllocError);

                    float global_photoionization_rate = 0.;
                    int gstat = p21_cuda_ion_global_means(cuda_ctx, &global_xH,
                                                          &global_photoionization_rate);
                    if (gstat != 0) Throw(gstat > 0 ? gstat : MemoryAllocError);

                    if (astro_options_global->RECOMB_MODEL == RECOMB_MODEL_HOMOGENEOUS) {
                        double dNrec_global =
                            splined_recombination_rate(ionbox_constants.stored_redshift,
                                                       global_photoionization_rate) *
                            ionbox_constants.fabs_dtdz * ionbox_constants.dz * (1. - global_xH);
                        double cumulative_recomb_global =
                            ((prev_redshift >= 1)
                                 ? previous_ionize_box->cumulative_recombinations[0]
                                 : 0.0) +
                            dNrec_global;
                        if (isfinite(cumulative_recomb_global) == 0) Throw(InfinityorNaNError);
                        box->cumulative_recombinations[0] = cumulative_recomb_global;
                    } else if (astro_options_global->RECOMB_MODEL == RECOMB_MODEL_INHOMOGENEOUS) {
                        int irec_stat = p21_cuda_ion_recomb_inhomo(cuda_ctx, &cuda_params);
                        if (irec_stat != 0) Throw(irec_stat > 0 ? irec_stat : MemoryAllocError);
                    }

                    if (!ionbox_constants.fix_mean) {
                        box->nion_unconditional_acg = cuda_radius.nion_conditional_ave_acg;
                        box->nion_unconditional_mcg = cuda_radius.nion_conditional_ave_mcg;
                    }

                    int fin_stat = p21_cuda_ion_finish(cuda_ctx, &cuda_params, box);
                    if (fin_stat != 0) Throw(fin_stat > 0 ? fin_stat : MemoryAllocError);
                }

                LOG_DEBUG("global_xH = %e", global_xH);
                p21_cuda_ion_end(cuda_ctx);
                cuda_ctx = NULL;
                free_conditional_tables();
                free(radii_spec);
                radii_spec = NULL;
                LOG_DEBUG("finished!\n");
                return 0;
            }
        }
#endif

#pragma omp parallel shared(box) private(ct) num_threads(simulation_options_global -> N_THREADS)
        {
#pragma omp for
            for (ct = 0; ct < HII_TOT_NUM_PIXELS; ct++) {
                box->z_reion[ct] = -1.0;
            }
        }

        LOG_SUPER_DEBUG("z_reion init: ");
        debugSummarizeBox(box->z_reion, simulation_options_global->HII_DIM,
                          simulation_options_global->HII_DIM, HII_D_PARA, STANDARD_LAYOUT, "  ");

        // CONSTRUCT GRIDS OUTSIDE R LOOP HERE
        // if we don't have a previous ionised box, make a fake one here
        if (prev_redshift < 1)
            setup_first_z_prevbox(previous_ionize_box, previous_perturbed_field, n_radii);

        struct FilteredGrids *grid_struct;
        allocate_fftw_grids(&grid_struct);

        // Find the mass limits and average turnovers
        double mturn_acg_avg = 0., mturn_mcg_avg = 0.;
        if (ionbox_constants.lagrangian_source_grids) {
            // Here these are only used for the global calculations
            box->log10_mturn_ave_acg = emissivity_fields->log10_mturn_acg_ave;
            box->log10_mturn_ave_mcg = emissivity_fields->log10_mturn_mcg_ave;
            mturn_acg_avg = pow(10., emissivity_fields->log10_mturn_acg_ave);
            mturn_mcg_avg = pow(10., emissivity_fields->log10_mturn_mcg_ave);
        } else if (ionbox_constants.mass_dep_zeta) {
            LOG_SUPER_DEBUG(
                "Calculating and outputting Mcrit boxes for atomic and molecular halos...");
            calculate_mcrit_boxes(previous_ionize_box, spin_temp, ini_boxes, &ionbox_constants,
                                  grid_struct->log10_mturn_acg_grid_unfiltered,
                                  grid_struct->log10_mturn_mcg_grid_unfiltered,
                                  &(box->log10_mturn_ave_acg), &(box->log10_mturn_ave_mcg));

            mturn_acg_avg = pow(10., box->log10_mturn_ave_acg);
            mturn_mcg_avg = pow(10., box->log10_mturn_ave_mcg);
            LOG_DEBUG("average log10 turnover masses are %.2f and %.2f for ACGs and MCGs",
                      box->log10_mturn_ave_acg, box->log10_mturn_ave_mcg);
        } else {
            // just store the sharp cutoff mass
            mturn_acg_avg = ionbox_constants.M_min;
            box->log10_mturn_ave_acg = log10(ionbox_constants.M_min);
            box->log10_mturn_ave_mcg = 0.0;  // not used
        }
        // lets check if we are going to bother with computing the inhmogeneous field at all...
        global_xH = 0.0;

        if (astro_options_global->INTEGRATION_METHOD_ACGS == INTEGRATION_METHOD_GAUSS_LEGENDRE ||
            (astro_options_global->USE_MCGS &&
             astro_options_global->INTEGRATION_METHOD_MCGS == INTEGRATION_METHOD_GAUSS_LEGENDRE))
            initialise_GL(ionbox_constants.lnMmin, ionbox_constants.lnMmax_gl);

        double nion_limit_acg;
        double nion_limit_mcg;
        set_unconditional_nion(&ionbox_constants, previous_ionize_box, box, mturn_acg_avg,
                               mturn_mcg_avg, &nion_limit_acg, &nion_limit_mcg);
        double unconditional_nion = box->nion_unconditional_acg + box->nion_unconditional_mcg;

        // TODO: change this from an if-else to an early-exit / cleanup call
        if (unconditional_nion < HII_ROUND_ERR) {  // way too small to ionize anything...
            LOG_DEBUG("Unconditional N_ion %.3e too small to ionize, stopping early",
                      unconditional_nion);
            global_xH = set_fully_neutral_box(box, spin_temp, perturbed_field, &ionbox_constants);
        } else {
            // DO THE R2C TRANSFORMS
            // TODO: add debug average printing to these boxes
            // TODO: put a flag for to turn off clipping instead of putting the wide limits
            prepare_box_for_filtering(perturbed_field->density, grid_struct->deltax_unfiltered,
                                      ionbox_constants.photoncons_adjustment_factor, -1., 1e6);
            if (ionbox_constants.lagrangian_source_grids) {
                prepare_box_for_filtering(emissivity_fields->n_ion, grid_struct->stars_unfiltered,
                                          1., 0., 1e20);
                if (uses_recombination(astro_options_global->RECOMB_MODEL)) {
                    prepare_box_for_filtering(emissivity_fields->fesc_weighted_sfrd,
                                              grid_struct->sfr_unfiltered, 1., 0., 1e20);
                }
            } else {
                if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
                    dft_r2c_cube(matter_options_global->USE_FFTW_WISDOM,
                                 simulation_options_global->HII_DIM, HII_D_PARA,
                                 simulation_options_global->N_THREADS,
                                 grid_struct->log10_mturn_acg_grid_unfiltered);
                    for (ct = 0; ct < HII_KSPACE_NUM_PIXELS; ct++) {
                        grid_struct->log10_mturn_acg_grid_unfiltered[ct] /=
                            (float)HII_TOT_NUM_PIXELS;
                    }
                }
                if (astro_options_global->USE_MCGS) {
                    prepare_box_for_filtering(previous_perturbed_field->density,
                                              grid_struct->prev_deltax_unfiltered, 1., -1, 1e6);
                    // since the turnover mass boxes were assigned separately (they needed more
                    // complex functions)...
                    dft_r2c_cube(matter_options_global->USE_FFTW_WISDOM,
                                 simulation_options_global->HII_DIM, HII_D_PARA,
                                 simulation_options_global->N_THREADS,
                                 grid_struct->log10_mturn_mcg_grid_unfiltered);
                    for (ct = 0; ct < HII_KSPACE_NUM_PIXELS; ct++) {
                        grid_struct->log10_mturn_mcg_grid_unfiltered[ct] /=
                            (float)HII_TOT_NUM_PIXELS;
                    }
                }
            }
            if (astro_options_global->USE_TS_FLUCT) {
                prepare_box_for_filtering(spin_temp->xray_ionised_fraction,
                                          grid_struct->xe_unfiltered, 1., 0, 1.);
            }

            if (ionbox_constants.filter_recombinations) {
                prepare_box_for_filtering(previous_ionize_box->cumulative_recombinations,
                                          grid_struct->N_rec_unfiltered, 1., 0, 1e20);
            }
            LOG_SUPER_DEBUG("FFTs performed");

            // *************************************************************************************
            // //
            // ***************** LOOP THROUGH THE FILTER RADII (in Mpc)  ***************************
            // //
            // *************************************************************************************
            // // set the max radius we will use, making sure we are always sampling the same values
            // of radius (this avoids aliasing differences w redshift)

            int R_ct;
            struct RadiusSpec curr_radius;
            for (R_ct = n_radii; R_ct--;) {
                curr_radius = radii_spec[R_ct];

                // TODO: As far as I can tell, This was the previous behaviour with the while loop
                //   So if the cell size is smaller than the minimum mass (rare) we still filter the
                //   last step and don't assign any partial ionisaitons
                if (ionbox_constants.M_min > RtoM(curr_radius.R)) {
                    LOG_DEBUG("Radius %.2e Mass %.2e smaller than minimum %.2e, stopping...",
                              radii_spec[R_ct].R, radii_spec[R_ct].M_max_R, ionbox_constants.M_min);
                    break;
                }
                LOG_ULTRA_DEBUG("while loop for until RtoM(R)=%f reaches M_MIN=%f",
                                RtoM(curr_radius.R), ionbox_constants.M_min);

                // do all the filtering and inverse transform
                copy_filter_transform(grid_struct, &ionbox_constants, curr_radius);

                bool need_prev_ion = astro_options_global->USE_MCGS &&
                                     (previous_ionize_box->nion_unconditional_mcg +
                                          previous_ionize_box->nion_unconditional_acg >
                                      1e-4);

                if (!ionbox_constants.lagrangian_source_grids) {
                    setup_integration_tables(grid_struct, &ionbox_constants, curr_radius,
                                             need_prev_ion);
                }

                calculate_conditional_nion(box, previous_ionize_box, grid_struct, &ionbox_constants,
                                           &curr_radius);
                // To avoid ST_over_PS becoming nan when N_ion = 0, I set N_ion = FRACT_FLOAT_ERR.
                // TODO: This was the previous behaviour, but is this right?
                // setting the *total* to the minimum for the adjustment factor,
                // then clipping the grid in the loop below?
                if (ionbox_constants.mass_dep_zeta) {
                    if (curr_radius.nion_conditional_ave_acg <= nion_limit_acg)
                        curr_radius.nion_conditional_ave_acg = nion_limit_acg;
                    if (astro_options_global->USE_MCGS) {
                        if (curr_radius.nion_conditional_ave_mcg <= nion_limit_mcg)
                            curr_radius.nion_conditional_ave_mcg = nion_limit_mcg;
                    }
                } else {
                    if (curr_radius.nion_conditional_ave_acg <= FRACT_FLOAT_ERR)
                        curr_radius.nion_conditional_ave_acg = FRACT_FLOAT_ERR;
                }

                find_ionised_regions(box, previous_ionize_box, perturbed_field, spin_temp,
                                     curr_radius, &ionbox_constants, grid_struct, nion_limit_acg,
                                     nion_limit_mcg);

#if LOG_LEVEL >= ULTRA_DEBUG_LEVEL
                LOG_ULTRA_DEBUG("z_reion after R=%f: ", curr_radius.R);
                debugSummarizeBox(box->z_reion, simulation_options_global->HII_DIM,
                                  simulation_options_global->HII_DIM, HII_D_PARA, STANDARD_LAYOUT,
                                  "  ");
#endif
            }
            if (!matter_options_global->MINIMIZE_MEMORY) {
                set_ionized_temperatures(box, perturbed_field, spin_temp, &ionbox_constants);
            }

            // find the neutral fraction
            global_xH = 0;
            float global_photoionization_rate = 0;

#pragma omp parallel shared(box) private(ct) num_threads(simulation_options_global -> N_THREADS)
            {
#pragma omp for reduction(+ : global_xH, global_photoionization_rate)
                for (ct = 0; ct < HII_TOT_NUM_PIXELS; ct++) {
                    global_xH += box->neutral_fraction[ct];
                    if (astro_options_global->RECOMB_MODEL == RECOMB_MODEL_HOMOGENEOUS) {
                        global_photoionization_rate += box->ionisation_rate_G12[ct];
                    }
                }
            }
            global_xH /= (float)HII_TOT_NUM_PIXELS;
            global_photoionization_rate /= (float)HII_TOT_NUM_PIXELS;

            if (isfinite(global_xH) == 0) {
                LOG_ERROR(
                    "Neutral fraction is either infinite or a Nan. Something has gone wrong in the "
                    "ionisation calculation!");
                Throw(InfinityorNaNError);
            }

            // update the N_rec field
            if (uses_recombination(astro_options_global->RECOMB_MODEL)) {
                set_recombination_rates(box, previous_ionize_box, perturbed_field,
                                        &ionbox_constants, global_xH, global_photoionization_rate);
            }

            if (!ionbox_constants.fix_mean) {
                // if we don't fix the mean, make the nion_unconditional in the output reflect the
                // box since currently it is the global expected mean from the Unconditional MF
                box->nion_unconditional_acg = curr_radius.nion_conditional_ave_acg;
                box->nion_unconditional_mcg = curr_radius.nion_conditional_ave_mcg;
            }
        }

        LOG_DEBUG("global_xH = %e", global_xH);
        free_fftw_grids(grid_struct);

        // This function checks for allocation so don't worry about double-freeing tables
        free_conditional_tables();

        free(radii_spec);

        LOG_DEBUG("finished!\n");

    }  // End of Try()

    Catch(status) {
        if (cuda_ctx) {
            p21_cuda_ion_end(cuda_ctx);
        }
        free_conditional_tables();
        free(radii_spec);
        return (status);
    }
    return (0);
}
