/* This file defines specific interpolation table initialisation functions, kept separate from the
   general interpolation table routines In order to allow them to use calculations based on other
   interpolation tables. Most importantly these fucntions require those from ps.c which requires the
   sigma(M) interpolation tables */
#include "interp_tables.h"

#include <gsl/gsl_errno.h>
#include <gsl/gsl_integration.h>
#include <gsl/gsl_interp.h>
#include <gsl/gsl_roots.h>
#include <gsl/gsl_spline.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#include "Constants.h"
#include "InputParameters.h"
#include "cexcept.h"
#include "cosmology.h"
#include "cuda/cuda_api.h"
#include "exceptions.h"
#include "hmf.h"
#include "interpolation.h"
#include "logger.h"

// fixed limits and bin numbers for tables
#define NDELTA 400
#define NMTURN 50  // 100
// NOTE: The ACG limits below were chosen based on the fact that atomic cooling threshold is
// ~10^7.06 M_sun at z=40,
//       while the reionization feedback should not go past ~10^10 M_sun (see Fig. 2 in
//       https://arxiv.org/pdf/1301.6776)
#define LOG10_MTURN_ACG_MAX ((double)(10))
#define LOG10_MTURN_ACG_MIN ((double)(7.))
// TODO: Not sure it's really necessary to have the MCG lower limit to be 5 - 9e-8, and not
// simply 5. Even if we set the M_TURN_STELLAR_FEEDBACK to be 5, the feedback-free molecular cooling
// threshold is ~10^5.1 at z=40
#define LOG10_MTURN_MCG_MAX ((double)(10))
#define LOG10_MTURN_MCG_MIN ((double)(5. - 9e-8))
#define MAX_ITER_RF 200
#define N_MASS_INTERP 300
/* Number of interpolation points for the interpolation table for the value of the density field */
#define N_DENS_INTERP (int)(400)

// we need to define a density minimum for the tables, since we are in lagrangian density / linear
// growth it's possible to go below -1 so we explicitly set a minimum here which sets table limits
// and puts no halos in cells below that (Lagrangian) density

// Tables for the grids
static RGTable1D SFRD_z_table_acg = {.allocated = false};
static RGTable1D Nion_z_table_acg = {.allocated = false};
static RGTable1D Xray_z_table_1D = {.allocated = false};
static RGTable2D SFRD_z_table_mcg = {.allocated = false};
static RGTable2D Nion_z_table_mcg = {.allocated = false};
static RGTable2D Xray_z_table_2D = {.allocated = false};

static RGTable1D_f SFRD_conditional_table1D_acg = {.allocated = false};
static RGTable2D_f SFRD_conditional_table2D_acg = {.allocated = false};
static RGTable2D_f SFRD_conditional_table2D_mcg = {.allocated = false};
static RGTable1D_f Xray_conditional_table1D_acg = {.allocated = false};
static RGTable2D_f Xray_conditional_table2D_acg = {.allocated = false};
static RGTable2D_f Xray_conditional_table2D_mcg = {.allocated = false};
static RGTable1D_f Nion_conditional_table1D_acg = {.allocated = false};
static RGTable2D_f Nion_conditional_table2D_acg = {.allocated = false};
static RGTable2D_f Nion_conditional_table2D_mcg = {.allocated = false};
static RGTable2D_f Nion_conditional_table2D_acg_prev = {.allocated = false};
static RGTable2D_f Nion_conditional_table2D_mcg_prev = {.allocated = false};

// Tables for the catalogues
static RGTable1D Nhalo_table = {.allocated = false};
static RGTable1D Fcoll_table = {.allocated = false};
static RGTable2D Nhalo_inv_table = {.allocated = false};

// Tables for the old parametrization
static RGTable1D fcoll_z_table = {.allocated = false};
static RGTable1D_f fcoll_conditional_table = {
    .allocated = false,
};
static RGTable1D_f dfcoll_conditional_table = {
    .allocated = false,
};

// J table for binary split algorithm
static RGTable1D J_split_table = {.allocated = false};

// Sigma inverse table for partition algorithm
// Since we want to easily construct it from the sigma table, it won't be uniform so use GSL
// TODO: Consider a rootfind on the integrals for accuracy and speed if we want an RGTable
//       It should only need one calculation per run
static gsl_spline *Sigma_inv_table;
static gsl_interp_accel *Sigma_inv_table_acc;
#pragma omp threadprivate(Sigma_inv_table_acc)

// Sigma interpolation tables
static RGTable1D_f Sigma_InterpTable = {
    .allocated = false,
};
static RGTable1D_f dSigmasqdm_InterpTable = {
    .allocated = false,
};

// NOTE: this table is initialised for up to N_redshift x N_Mturn, but only called N_filter times to
// assign ST_over_PS in Spintemp.
//   It may be better to just do the integrals at each R
void initialize_sfrd_unconditional_tables(int Nbin, float zmin, float zmax, ScalingConstants *sc) {
    int i, j;
    double Mmax = M_MAX_INTEGRAL;
    double lnMmax = log(Mmax);

    LOG_SUPER_DEBUG("initing SFRD spline from %.2f to %.2f", zmin, zmax);

    if (!SFRD_z_table_acg.allocated) {
        allocate_RGTable1D(Nbin, &SFRD_z_table_acg);
    }
    if (astro_options_global->USE_MCGS && !SFRD_z_table_mcg.allocated) {
        allocate_RGTable2D(Nbin, NMTURN, &SFRD_z_table_mcg);
    }

    SFRD_z_table_acg.x_min = zmin;
    SFRD_z_table_acg.x_width = (zmax - zmin) / ((double)Nbin - 1.);
    if (astro_options_global->USE_MCGS) {
        SFRD_z_table_mcg.x_min = zmin;
        SFRD_z_table_mcg.x_width = (zmax - zmin) / ((double)Nbin - 1.);
        SFRD_z_table_mcg.y_min = LOG10_MTURN_MCG_MIN;
        SFRD_z_table_mcg.y_width =
            (LOG10_MTURN_MCG_MAX - LOG10_MTURN_MCG_MIN) / ((double)NMTURN - 1.);
    }

#pragma omp parallel private(i, j) num_threads(simulation_options_global -> N_THREADS)
    {
        ScalingConstants sc_z;
        double mturn_mcg;
        double z_val;
        double lnMmin;
#pragma omp for
        for (i = 0; i < Nbin; i++) {
            z_val = SFRD_z_table_acg.x_min +
                    i * SFRD_z_table_acg.x_width;  // both tables will have the same values here
            sc_z = evolve_scaling_constants_to_redshift(z_val, sc, false);
            lnMmin = log(minimum_source_mass(z_val, true));
            // TODO: at the moment, we use the homogeneous (feedback-free) ACG turnover mass for the
            // ACG SFRD table, since this interpolation table is only used within the scope of
            // SpinTemperatureBox.c, which currently cannot account for inhomogeneous reionization
            // feedback (see https://github.com/21cmfast/21cmFAST/issues/470), see comments in
            // SpinTemperatureBox.c and evaluate_sfrd_unconditional_acg. It is important to remember
            // to allow to have a 2D interpolation table for the ACG SFRD table in the future when
            // issue #470 is fixed!
            SFRD_z_table_acg.y_arr[i] =
                sfrd_unconditional_acg(z_val, lnMmin, lnMmax, sc_z.mturn_acg_homogeneous, &sc_z);
            if (isfinite(SFRD_z_table_acg.y_arr[i]) == 0) {
                LOG_ERROR("Detected either an infinite or NaN value in SFRD table");
                Throw(TableGenerationError);
            }
            // NOTE: we use below homogeneous (feedback-free) ACG turnover mass, because if the
            // reionization feedback dominates, then the ACG turnover mass is higher than the atomic
            // cooling threshold, in which case the MCG contribution is negligible (see comment in
            // evaluate_sfrd_unconditional_mcg)
            if (astro_options_global->USE_MCGS) {
                for (j = 0; j < NMTURN; j++) {
                    mturn_mcg = pow(10, SFRD_z_table_mcg.y_min + j * SFRD_z_table_mcg.y_width);
                    SFRD_z_table_mcg.z_arr[i][j] = sfrd_unconditional_mcg(
                        z_val, lnMmin, lnMmax, sc_z.mturn_acg_homogeneous, mturn_mcg, &sc_z);
                    if (isfinite(SFRD_z_table_mcg.z_arr[i][j]) == 0) {
                        LOG_ERROR(
                            "Detected either an infinite or NaN value in SFRD_z_table_mcg table");
                        Throw(TableGenerationError);
                    }
                }
            }
        }
    }
}

// Unlike the SFRD spline, this one is used more due to the nu_tau_one() rootfind
// although still ignores reionisation feedback
void initialize_nion_unconditional_tables(int Nbin, float zmin, float zmax, ScalingConstants *sc) {
    int i, j;
    double Mmax = M_MAX_INTEGRAL;
    double lnMmax = log(Mmax);

    LOG_SUPER_DEBUG("initing Nion spline from %.2f to %.2f", zmin, zmax);

    if (!Nion_z_table_acg.allocated) {
        allocate_RGTable1D(Nbin, &Nion_z_table_acg);
    }
    if (astro_options_global->USE_MCGS && !Nion_z_table_mcg.allocated) {
        allocate_RGTable2D(Nbin, NMTURN, &Nion_z_table_mcg);
    }
    Nion_z_table_acg.x_min = zmin;
    Nion_z_table_acg.x_width = (zmax - zmin) / ((double)Nbin - 1.);
    if (astro_options_global->USE_MCGS) {
        Nion_z_table_mcg.x_min = zmin;
        Nion_z_table_mcg.x_width = (zmax - zmin) / ((double)Nbin - 1.);
        Nion_z_table_mcg.y_min = LOG10_MTURN_MCG_MIN;
        Nion_z_table_mcg.y_width =
            (LOG10_MTURN_MCG_MAX - LOG10_MTURN_MCG_MIN) / ((double)NMTURN - 1.);
    }

#pragma omp parallel private(i, j) num_threads(simulation_options_global -> N_THREADS)
    {
        ScalingConstants sc_z;
        double mturn_mcg;
        double z_val;
        double lnMmin;
#pragma omp for
        for (i = 0; i < Nbin; i++) {
            z_val = Nion_z_table_acg.x_min +
                    i * Nion_z_table_acg.x_width;  // both tables will have the same values here
            sc_z = evolve_scaling_constants_to_redshift(z_val, sc, false);
            // Minor note: while this is called in xray, we use it to estimate ionised fraction, do
            // we use ION_Tvir_MIN if applicable?
            lnMmin = log(minimum_source_mass(z_val, true));
            // TODO: at the moment, we use the homogeneous (feedback-free) ACG turnover mass for the
            // ACG Nion table, since this interpolation table is only used within the scope of
            // SpinTemperatureBox.c, which currently cannot account for inhomogeneous reionization
            // feedback (see https://github.com/21cmfast/21cmFAST/issues/470), see comments in
            // SpinTemperatureBox.c and evaluate_nion_unconditional_acg. It is important to remember
            // to allow to have a 2D interpolation table for the ACG Nion table in the future when
            // issue #470 is fixed!
            Nion_z_table_acg.y_arr[i] =
                nion_unconditional_acg(z_val, lnMmin, lnMmax, sc_z.mturn_acg_homogeneous, &sc_z);
            if (isfinite(Nion_z_table_acg.y_arr[i]) == 0) {
                LOG_ERROR("Detected either an infinite or NaN value in Nion_z_table_acg");
                Throw(TableGenerationError);
            }
            // NOTE: we use below homogeneous (feedback-free) ACG turnover mass, because if the
            // reionization feedback dominates, then the ACG turnover mass is higher than the atomic
            // cooling threshold, in which case the MCG contribution is negligible (see comment in
            // evaluate_nion_conditional_mcg)
            if (astro_options_global->USE_MCGS) {
                for (j = 0; j < NMTURN; j++) {
                    mturn_mcg = pow(10, Nion_z_table_mcg.y_min + j * Nion_z_table_mcg.y_width);
                    Nion_z_table_mcg.z_arr[i][j] = nion_unconditional_mcg(
                        z_val, lnMmin, lnMmax, sc_z.mturn_acg_homogeneous, mturn_mcg, &sc_z);
                    if (isfinite(Nion_z_table_mcg.z_arr[i][j]) == 0) {
                        LOG_ERROR("Detected either an infinite or NaN value in Nion_z_table_mcg");
                        Throw(TableGenerationError);
                    }
                }
            }
        }
    }
}

void initialize_fcoll_conditional_eps_tables(double min_dens, double max_dens, double zpp,
                                             double growth_zpp, double smin_zpp, double smax_zpp) {
    int i;
    double dens;

    LOG_SUPER_DEBUG("Initialising FgtrM table between delta %.3e and %.3e, sigma %.3e and %.3e",
                    min_dens, max_dens, smin_zpp, smax_zpp);

    if (!fcoll_conditional_table.allocated) {
        allocate_RGTable1D_f(N_DENS_INTERP, &fcoll_conditional_table);
    }
    fcoll_conditional_table.x_min = min_dens;
    fcoll_conditional_table.x_width = (max_dens - min_dens) / (N_DENS_INTERP - 1.);
    if (!dfcoll_conditional_table.allocated) {
        allocate_RGTable1D_f(N_DENS_INTERP, &dfcoll_conditional_table);
    }
    dfcoll_conditional_table.x_min = fcoll_conditional_table.x_min;
    dfcoll_conditional_table.x_width = fcoll_conditional_table.x_width;

    for (i = 0; i < N_DENS_INTERP; i++) {
        dens = fcoll_conditional_table.x_min + i * fcoll_conditional_table.x_width;
        fcoll_conditional_table.y_arr[i] =
            fcoll_conditional_eps(growth_zpp, dens, smin_zpp, smax_zpp);
        dfcoll_conditional_table.y_arr[i] =
            dfcoll_dz_conditional_eps(zpp, smin_zpp, dens, smax_zpp);
    }
}

void initialize_fcoll_unconditional_table(double zmin, double zmax, bool x_ray) {
    int i;
    double z_val, M_min, lnMmin, lnMmax;

    fcoll_z_table.x_min = zmin;
    fcoll_z_table.x_width = 0.1;

    int n_z = (int)ceil((zmax - zmin) / fcoll_z_table.x_width) + 1;

    if (!fcoll_z_table.allocated) {
        allocate_RGTable1D(n_z, &fcoll_z_table);
    }

    for (i = 0; i < n_z; i++) {
        z_val = fcoll_z_table.x_min + i * fcoll_z_table.x_width;
        M_min = minimum_source_mass(z_val, x_ray);
        lnMmin = log(M_min);
        lnMmax = log(fmax(M_MAX_INTEGRAL, M_min * 100));

        // if we are press-schechter we can save time by calling the erfc
        if (matter_options_global->HMF == HMF_PS)
            fcoll_z_table.y_arr[i] = fcoll_unconditional_eps(z_val, M_min);
        else {
            if (astro_options_global->INTEGRATION_METHOD_ACGS ==
                    INTEGRATION_METHOD_GAUSS_LEGENDRE ||
                (astro_options_global->USE_MCGS && astro_options_global->INTEGRATION_METHOD_MCGS ==
                                                       INTEGRATION_METHOD_GAUSS_LEGENDRE))
                initialise_GL(lnMmin, lnMmax);
            fcoll_z_table.y_arr[i] = fcoll_unconditional(z_val, lnMmin, lnMmax);
        }
    }
}

// NOTE: it would be slightly less accurate but maybe faster to tabulate in linear delta, linear
// Fcoll rather than linear-log, check the profiles
void initialize_nion_conditional_tables(double z, double min_density, double max_density,
                                        double Mmin, double Mmax, double Mcond,
                                        ScalingConstants *sc, bool prev) {
    int i, j;
    double overdense_table[NDELTA];
    double mturns_acg[NMTURN], mturns_mcg[NMTURN];
    RGTable2D_f *table_acg_2d, *table_mcg_2d;

    LOG_SUPER_DEBUG("Initialising Nion conditional table at mass %.2e from delta %.2e to %.2e",
                    Mcond, min_density, max_density);

    double lnM_condition = log(Mcond);
    double growthf = dicke(z);
    double lnMmin = log(Mmin);
    double lnMmax = log(Mmax);
    // sigma is always the condition, whereas lnMmax is just the integral limit
    double sigma2 = evaluate_sigma(lnM_condition);

    // The ACG table could become 2D (delta,mturn) if we apply the inhomogeneous reionization
    // feedback on the ACG turnover mass, otherwise it is 1D (delta) while mturn is set
    // deterministically by the redshift
    if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK &&
        source_model_is_mass_dependent(matter_options_global->SOURCE_MODEL)) {
        if (prev) {
            table_acg_2d = &Nion_conditional_table2D_acg_prev;
        } else {
            table_acg_2d = &Nion_conditional_table2D_acg;
        }
        if (!table_acg_2d->allocated) {
            allocate_RGTable2D_f(NDELTA, NMTURN, table_acg_2d);
        }
        table_acg_2d->x_min = min_density;
        table_acg_2d->x_width = (max_density - min_density) / (NDELTA - 1.);
        table_acg_2d->y_min = LOG10_MTURN_ACG_MIN;
        table_acg_2d->y_width = (LOG10_MTURN_ACG_MAX - LOG10_MTURN_ACG_MIN) / (NMTURN - 1.);

        for (i = 0; i < NMTURN; i++) {
            mturns_acg[i] =
                pow(10., LOG10_MTURN_ACG_MIN + (float)i / ((float)NMTURN - 1.) *
                                                   (LOG10_MTURN_ACG_MAX - LOG10_MTURN_ACG_MIN));
        }
    } else {
        if (!Nion_conditional_table1D_acg.allocated) {
            allocate_RGTable1D_f(NDELTA, &Nion_conditional_table1D_acg);
        }
        Nion_conditional_table1D_acg.x_min = min_density;
        Nion_conditional_table1D_acg.x_width = (max_density - min_density) / (NDELTA - 1.);
    }

    // The MCG table is always 2D (delta,mturn) even without reionization feedback,
    // because of the inhomogeneous LW and v_cb feedbacks
    if (astro_options_global->USE_MCGS) {
        if (prev) {
            table_mcg_2d = &Nion_conditional_table2D_mcg_prev;
        } else {
            table_mcg_2d = &Nion_conditional_table2D_mcg;
        }
        if (!table_mcg_2d->allocated) {
            allocate_RGTable2D_f(NDELTA, NMTURN, table_mcg_2d);
        }
        table_mcg_2d->x_min = min_density;
        table_mcg_2d->x_width = (max_density - min_density) / (NDELTA - 1.);
        table_mcg_2d->y_min = LOG10_MTURN_MCG_MIN;
        table_mcg_2d->y_width = (LOG10_MTURN_MCG_MAX - LOG10_MTURN_MCG_MIN) / (NMTURN - 1.);

        for (i = 0; i < NMTURN; i++) {
            mturns_mcg[i] =
                pow(10., LOG10_MTURN_MCG_MIN + (float)i / ((float)NMTURN - 1.) *
                                                   (LOG10_MTURN_MCG_MAX - LOG10_MTURN_MCG_MIN));
        }
    }

    for (i = 0; i < NDELTA; i++) {
        overdense_table[i] =
            min_density + (float)i / ((float)NDELTA - 1.) * (max_density - min_density);
    }

#pragma omp parallel private(i, j) num_threads(simulation_options_global -> N_THREADS)
    {
#pragma omp for
        for (i = 0; i < NDELTA; i++) {
            if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK &&
                source_model_is_mass_dependent(matter_options_global->SOURCE_MODEL)) {
                for (j = 0; j < NMTURN; j++) {
                    table_acg_2d->z_arr[i][j] = log(nion_conditional_acg(
                        growthf, lnMmin, lnMmax, lnM_condition, sigma2, overdense_table[i],
                        mturns_acg[j], sc, astro_options_global->INTEGRATION_METHOD_ACGS));

                    if (table_acg_2d->z_arr[i][j] < -40.) table_acg_2d->z_arr[i][j] = -40.;
                    if (isfinite(table_acg_2d->z_arr[i][j]) == 0) {
                        LOG_ERROR("Detected either an infinite or NaN value in table_acg_2d");
                        Throw(TableGenerationError);
                    }
                }
            } else {
                // use homogeneous (feedback-free) ACG turnover mass
                Nion_conditional_table1D_acg.y_arr[i] = log(nion_conditional_acg(
                    growthf, lnMmin, lnMmax, lnM_condition, sigma2, overdense_table[i],
                    sc->mturn_acg_homogeneous, sc, astro_options_global->INTEGRATION_METHOD_ACGS));
                if (Nion_conditional_table1D_acg.y_arr[i] < -40.)
                    Nion_conditional_table1D_acg.y_arr[i] = -40.;
                if (isfinite(Nion_conditional_table1D_acg.y_arr[i]) == 0) {
                    LOG_ERROR(
                        "Detected either an infinite or NaN value in Nion_conditional_table1D_acg");
                    Throw(TableGenerationError);
                }
            }

            if (astro_options_global->USE_MCGS) {
                for (j = 0; j < NMTURN; j++) {
                    // NOTE: we use below homogeneous (feedback-free) ACG turnover mass, because if
                    // the reionization feedback dominates, then the ACG turnover mass is higher
                    // than the atomic cooling threshold, in which case the MCG contribution is
                    // negligible (see comment in evaluate_nion_conditional_mcg)
                    table_mcg_2d->z_arr[i][j] = log(nion_conditional_mcg(
                        growthf, lnMmin, lnMmax, lnM_condition, sigma2, overdense_table[i],
                        sc->mturn_acg_homogeneous, mturns_mcg[j], sc,
                        astro_options_global->INTEGRATION_METHOD_MCGS));

                    if (table_mcg_2d->z_arr[i][j] < -40.) table_mcg_2d->z_arr[i][j] = -40.;
                    if (isfinite(table_mcg_2d->z_arr[i][j]) == 0) {
                        LOG_ERROR("Detected either an infinite or NaN value in table_mcg_2d");
                        Throw(TableGenerationError);
                    }
                }
            }
        }
    }
}

void initialize_sfrd_conditional_tables(double z, double min_density, double max_density,
                                        double Mmin, double Mmax, double Mcond,
                                        ScalingConstants *sc) {
    int i, j;
    double overdense_table[NDELTA];
    double mturns_acg[NMTURN], mturns_mcg[NMTURN];

    LOG_SUPER_DEBUG("Initialising SFRD conditional table at mass %.2e from delta %.2e to %.2e",
                    Mcond, min_density, max_density);

    double lnM_condition = log(Mcond);
    double growthf = dicke(z);
    double lnMmin = log(Mmin);
    double lnMmax = log(Mmax);
    // sigma is always the condition, whereas lnMmax is just the integral limit
    double sigma2 = evaluate_sigma(lnM_condition);

    // The ACG table could become 2D (delta,mturn) if we apply the inhomogeneous reionization
    // feedback on the ACG turnover mass, otherwise it is 1D (delta) while mturn is set
    // deterministically by the redshift
    if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK &&
        source_model_is_mass_dependent(matter_options_global->SOURCE_MODEL)) {
        if (!SFRD_conditional_table2D_acg.allocated) {
            allocate_RGTable2D_f(NDELTA, NMTURN, &SFRD_conditional_table2D_acg);
        }
        SFRD_conditional_table2D_acg.x_min = min_density;
        SFRD_conditional_table2D_acg.x_width = (max_density - min_density) / (NDELTA - 1.);
        SFRD_conditional_table2D_acg.y_min = LOG10_MTURN_ACG_MIN;
        SFRD_conditional_table2D_acg.y_width =
            (LOG10_MTURN_ACG_MAX - LOG10_MTURN_ACG_MIN) / (NMTURN - 1.);

        for (i = 0; i < NMTURN; i++) {
            mturns_acg[i] =
                pow(10., LOG10_MTURN_ACG_MIN + (float)i / ((float)NMTURN - 1.) *
                                                   (LOG10_MTURN_ACG_MAX - LOG10_MTURN_ACG_MIN));
        }
    } else {
        if (!SFRD_conditional_table1D_acg.allocated) {
            allocate_RGTable1D_f(NDELTA, &SFRD_conditional_table1D_acg);
        }
        SFRD_conditional_table1D_acg.x_min = min_density;
        SFRD_conditional_table1D_acg.x_width = (max_density - min_density) / (NDELTA - 1.);
    }

    // The MCG table is always 2D (delta,mturn) even without reionization feedback,
    // because of the inhomogeneous LW and v_cb feedbacks
    if (astro_options_global->USE_MCGS) {
        if (!SFRD_conditional_table2D_mcg.allocated) {
            allocate_RGTable2D_f(NDELTA, NMTURN, &SFRD_conditional_table2D_mcg);
        }
        SFRD_conditional_table2D_mcg.x_min = min_density;
        SFRD_conditional_table2D_mcg.x_width = (max_density - min_density) / (NDELTA - 1.);
        SFRD_conditional_table2D_mcg.y_min = LOG10_MTURN_MCG_MIN;
        SFRD_conditional_table2D_mcg.y_width =
            (LOG10_MTURN_MCG_MAX - LOG10_MTURN_MCG_MIN) / (NMTURN - 1.);

        for (i = 0; i < NMTURN; i++) {
            mturns_mcg[i] =
                pow(10., LOG10_MTURN_MCG_MIN + (float)i / ((float)NMTURN - 1.) *
                                                   (LOG10_MTURN_MCG_MAX - LOG10_MTURN_MCG_MIN));
        }
    }

    for (i = 0; i < NDELTA; i++) {
        overdense_table[i] =
            min_density + (float)i / ((float)NDELTA - 1.) * (max_density - min_density);
    }

#pragma omp parallel private(i, j) num_threads(simulation_options_global -> N_THREADS)
    {
#pragma omp for
        for (i = 0; i < NDELTA; i++) {
            if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK &&
                source_model_is_mass_dependent(matter_options_global->SOURCE_MODEL)) {
                for (j = 0; j < NMTURN; j++) {
                    SFRD_conditional_table2D_acg.z_arr[i][j] = log(sfrd_conditional_acg(
                        growthf, lnMmin, lnMmax, lnM_condition, sigma2, overdense_table[i],
                        mturns_acg[j], sc, astro_options_global->INTEGRATION_METHOD_ACGS));

                    if (SFRD_conditional_table2D_acg.z_arr[i][j] < -50.)
                        SFRD_conditional_table2D_acg.z_arr[i][j] = -50.;
                    if (isfinite(SFRD_conditional_table2D_acg.z_arr[i][j]) == 0) {
                        LOG_ERROR(
                            "Detected either an infinite or NaN value in "
                            "SFRD_conditional_table2D_acg");
                        Throw(TableGenerationError);
                    }
                }
            } else {
                // use homogeneous (feedback-free) ACG turnover mass
                SFRD_conditional_table1D_acg.y_arr[i] = log(sfrd_conditional_acg(
                    growthf, lnMmin, lnMmax, lnM_condition, sigma2, overdense_table[i],
                    sc->mturn_acg_homogeneous, sc, astro_options_global->INTEGRATION_METHOD_ACGS));

                if (SFRD_conditional_table1D_acg.y_arr[i] < -50.)
                    SFRD_conditional_table1D_acg.y_arr[i] = -50.;
                if (isfinite(SFRD_conditional_table1D_acg.y_arr[i]) == 0) {
                    LOG_ERROR(
                        "Detected either an infinite or NaN value in SFRD_conditional_table1D_acg");
                    Throw(TableGenerationError);
                }
            }

            if (astro_options_global->USE_MCGS) {
                for (j = 0; j < NMTURN; j++) {
                    // NOTE: we use below homogeneous (feedback-free) ACG turnover mass, because if
                    // the reionization feedback dominates, then the ACG turnover mass is higher
                    // than the atomic cooling threshold, in which case the MCG contribution is
                    // negligible (see comment in evaluate_sfrd_conditional_mcg)
                    SFRD_conditional_table2D_mcg.z_arr[i][j] = log(sfrd_conditional_mcg(
                        growthf, lnMmin, lnMmax, lnM_condition, sigma2, overdense_table[i],
                        sc->mturn_acg_homogeneous, mturns_mcg[j], sc,
                        astro_options_global->INTEGRATION_METHOD_MCGS));

                    if (SFRD_conditional_table2D_mcg.z_arr[i][j] < -50.)
                        SFRD_conditional_table2D_mcg.z_arr[i][j] = -50.;
                    if (isfinite(SFRD_conditional_table2D_mcg.z_arr[i][j]) == 0) {
                        LOG_ERROR(
                            "Detected either an infinite or NaN value in "
                            "SFRD_conditional_table2D_mcg");
                        Throw(TableGenerationError);
                    }
                }
            }
        }
    }
}

void initialize_xray_emissivity_conditional_tables(double redshift, double min_density,
                                                   double max_density, double Mmin, double Mmax,
                                                   double Mcond, ScalingConstants *sc) {
    int i, j;
    double overdense_table[NDELTA];
    double mturns_acg[NMTURN], mturns_mcg[NMTURN];

    LOG_SUPER_DEBUG("Initialising Xray conditional table at mass %.2e from delta %.2e to %.2e",
                    Mcond, min_density, max_density);

    double lnM_condition = log(Mcond);
    double growthf = dicke(redshift);
    double lnMmin = log(Mmin);
    double lnMmax = log(Mmax);
    // sigma is always the condition, whereas lnMmax is just the integral limit
    double sigma2 = evaluate_sigma(lnM_condition);

    // The ACG table could become 2D (delta,mturn) if we apply the inhomogeneous reionization
    // feedback on the ACG turnover mass, otherwise it is 1D (delta) while mturn is set
    // deterministically by the redshift
    if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
        if (!Xray_conditional_table2D_acg.allocated) {
            allocate_RGTable2D_f(NDELTA, NMTURN, &Xray_conditional_table2D_acg);
        }
        Xray_conditional_table2D_acg.x_min = min_density;
        Xray_conditional_table2D_acg.x_width = (max_density - min_density) / (NDELTA - 1.);
        Xray_conditional_table2D_acg.y_min = LOG10_MTURN_ACG_MIN;
        Xray_conditional_table2D_acg.y_width =
            (LOG10_MTURN_ACG_MAX - LOG10_MTURN_ACG_MIN) / (NMTURN - 1.);

        for (i = 0; i < NMTURN; i++) {
            mturns_acg[i] =
                pow(10., LOG10_MTURN_ACG_MIN + (float)i / ((float)NMTURN - 1.) *
                                                   (LOG10_MTURN_ACG_MAX - LOG10_MTURN_ACG_MIN));
        }
    } else {
        if (!Xray_conditional_table1D_acg.allocated) {
            allocate_RGTable1D_f(NDELTA, &Xray_conditional_table1D_acg);
        }
        Xray_conditional_table1D_acg.x_min = min_density;
        Xray_conditional_table1D_acg.x_width = (max_density - min_density) / (NDELTA - 1.);
    }

    // The MCG table is always 2D (delta,mturn) even without reionization feedback,
    // because of the inhomogeneous LW and v_cb feedbacks
    if (astro_options_global->USE_MCGS) {
        if (!Xray_conditional_table2D_mcg.allocated) {
            allocate_RGTable2D_f(NDELTA, NMTURN, &Xray_conditional_table2D_mcg);
        }
        Xray_conditional_table2D_mcg.x_min = min_density;
        Xray_conditional_table2D_mcg.x_width = (max_density - min_density) / (NDELTA - 1.);
        Xray_conditional_table2D_mcg.y_min = LOG10_MTURN_MCG_MIN;
        Xray_conditional_table2D_mcg.y_width =
            (LOG10_MTURN_MCG_MAX - LOG10_MTURN_MCG_MIN) / (NMTURN - 1.);

        for (i = 0; i < NMTURN; i++) {
            mturns_mcg[i] =
                pow(10., LOG10_MTURN_MCG_MIN + (float)i / ((float)NMTURN - 1.) *
                                                   (LOG10_MTURN_MCG_MAX - LOG10_MTURN_MCG_MIN));
        }
    }

    for (i = 0; i < NDELTA; i++) {
        overdense_table[i] =
            min_density + (float)i / ((float)NDELTA - 1.) * (max_density - min_density);
    }

#pragma omp parallel private(i, j) num_threads(simulation_options_global -> N_THREADS)
    {
#pragma omp for
        for (i = 0; i < NDELTA; i++) {
            if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
                for (j = 0; j < NMTURN; j++) {
                    Xray_conditional_table2D_acg.z_arr[i][j] = log(xray_emissivity_conditional_acg(
                        redshift, growthf, lnMmin, lnMmax, lnM_condition, sigma2,
                        overdense_table[i], mturns_acg[j], sc,
                        astro_options_global->INTEGRATION_METHOD_ACGS));

                    if (Xray_conditional_table2D_acg.z_arr[i][j] < -50.)
                        Xray_conditional_table2D_acg.z_arr[i][j] = -50.;
                    if (isfinite(Xray_conditional_table2D_acg.z_arr[i][j]) == 0) {
                        LOG_ERROR(
                            "Detected either an infinite or NaN value in "
                            "Xray_conditional_table2D_acg");
                        Throw(TableGenerationError);
                    }
                }
            } else {
                // use homogeneous (feedback-free) ACG turnover mass
                Xray_conditional_table1D_acg.y_arr[i] = log(xray_emissivity_conditional_acg(
                    redshift, growthf, lnMmin, lnMmax, lnM_condition, sigma2, overdense_table[i],
                    sc->mturn_acg_homogeneous, sc, astro_options_global->INTEGRATION_METHOD_ACGS));

                if (Xray_conditional_table1D_acg.y_arr[i] < -50.)
                    Xray_conditional_table1D_acg.y_arr[i] = -50.;
                if (isfinite(Xray_conditional_table1D_acg.y_arr[i]) == 0) {
                    LOG_ERROR(
                        "Detected either an infinite or NaN value in "
                        "Xray_conditional_table1D_acg");
                    Throw(TableGenerationError);
                }
            }

            if (astro_options_global->USE_MCGS) {
                for (j = 0; j < NMTURN; j++) {
                    // NOTE: we use below homogeneous (feedback-free) ACG turnover mass, because if
                    // the reionization feedback dominates,  then the ACG turnover mass is higher
                    // than the atomic cooling threshold, in which case the MCG contribution is
                    // negligible (see comment in evaluate_xray_emissivity_conditional_mcg)
                    Xray_conditional_table2D_mcg.z_arr[i][j] = log(xray_emissivity_conditional_mcg(
                        redshift, growthf, lnMmin, lnMmax, lnM_condition, sigma2,
                        overdense_table[i], sc->mturn_acg_homogeneous, mturns_mcg[j], sc,
                        astro_options_global->INTEGRATION_METHOD_MCGS));

                    if (Xray_conditional_table2D_mcg.z_arr[i][j] < -50.)
                        Xray_conditional_table2D_mcg.z_arr[i][j] = -50.;
                    if (isfinite(Xray_conditional_table2D_mcg.z_arr[i][j]) == 0) {
                        LOG_ERROR(
                            "Detected either an infinite or NaN value in "
                            "Xray_conditional_table2D_mcg");
                        Throw(TableGenerationError);
                    }
                }
            }
        }
    }
}

void initialize_dndm_tables(double xmin, double xmax, double ymin, double ymax, double growth_out,
                            double param, bool from_catalog) {
    int nx;
    double lnM_cond = 0.;
    double sigma_cond = 0.;
    LOG_SUPER_DEBUG("Initialising dNdM Tables from [%.2e,%.2e] (Intg. Limits %.2e %.2e)", xmin,
                    xmax, ymin, ymax);
    LOG_SUPER_DEBUG("D_out %.2e P %.2e from_cat %d", growth_out, param, from_catalog);

    if (!from_catalog) {
        lnM_cond = param;
        sigma_cond = evaluate_sigma(lnM_cond);
    }

    nx = simulation_options_global->N_COND_INTERP;

    double xa[nx];
    int i;
    // set up coordinate grids
    for (i = 0; i < nx; i++) xa[i] = xmin + (xmax - xmin) * ((double)i) / ((double)nx - 1);

    // allocate tables
    if (!Nhalo_table.allocated) allocate_RGTable1D(nx, &Nhalo_table);

    Nhalo_table.x_min = xmin;
    Nhalo_table.x_width = (xmax - xmin) / ((double)nx - 1);

    if (!Fcoll_table.allocated) allocate_RGTable1D(nx, &Fcoll_table);

    Fcoll_table.x_min = xmin;
    Fcoll_table.x_width = (xmax - xmin) / ((double)nx - 1);

#ifdef USE_CUDA
    if (p21_cuda_get_enabled() &&
        uses_interpolation_tables(matter_options_global->USE_INTERPOLATION_TABLES) &&
        Sigma_InterpTable.allocated && dSigmasqdm_InterpTable.allocated) {
        if (p21_cuda_fill_dndm_tables(nx, xmin, xmax, ymin, ymax, growth_out, param,
                                      from_catalog ? 1 : 0, Nhalo_table.y_arr,
                                      Fcoll_table.y_arr) == 0) {
            LOG_SUPER_DEBUG("Done (CUDA).");
            return;
        }
    }
#endif

#pragma omp parallel num_threads(simulation_options_global->N_THREADS) private(i) \
    firstprivate(sigma_cond, lnM_cond)
    {
        double x;
        double delta;

#pragma omp for
        for (i = 0; i < nx; i++) {
            x = xa[i];
            // set the condition
            if (from_catalog) {
                lnM_cond = x;
                sigma_cond = evaluate_sigma(lnM_cond);
                // barrier at descendant mass
                delta = get_delta_crit(matter_options_global->HMF, sigma_cond, param) / param *
                        growth_out;
            } else {
                delta = x;
            }

            Nhalo_table.y_arr[i] =
                nhalo_conditional(growth_out, ymin, ymax, lnM_cond, sigma_cond, delta, 0);
            Fcoll_table.y_arr[i] =
                fcoll_conditional(growth_out, ymin, ymax, lnM_cond, sigma_cond, delta, 0);
        }
    }
    LOG_SUPER_DEBUG("Done.");
}

struct rf_inv_params {
    double growthf;
    double lnM_cond;
    double M_cond;
    double delta;
    double sigma;

    double rf_norm;
    double rf_target;
};

double dndm_inv_f(double lnM_min, void *params) {
    struct rf_inv_params *p = (struct rf_inv_params *)params;
    double integral =
        nhalo_conditional(p->growthf, lnM_min, p->lnM_cond, p->lnM_cond, p->sigma, p->delta, 0);
    // This ensures that we never find the root if the ratio is zero, since that will set to M_cond
    double result =
        integral == 0 ? 2 * simulation_options_global->MIN_LOGPROB : log(integral / p->rf_norm);

    return result - p->rf_target;
}

// This table is N(>M | M_in), the CDF of dNdM_conditional
// NOTE: Assumes you give it ymin as the minimum lower-integral limit, and ymax as the maximum
//  `param` is either the constant log condition mass for the grid case (!from_catalog) OR the
//  descendant growth factor with from_catalog
void initialize_dndm_inverse_table(double xmin, double xmax, double lnM_min, double growth_out,
                                   double param, bool from_catalog) {
    LOG_SUPER_DEBUG("Initialising dNdM Tables from [%.2e,%.2e] (Intg. Min. %.2e)", xmin, xmax,
                    lnM_min);
    LOG_SUPER_DEBUG("D_out %.2e P %.2e up %d", growth_out, param, from_catalog);

    int nx = simulation_options_global->N_COND_INTERP;
    int np = simulation_options_global->N_PROB_INTERP;
    double xa[nx], pa[np];
    double rf_tol_abs = 1e-4;
    double rf_tol_rel = 0.;

    double lnM_cond = 0.;
    double sigma_cond = 0.;
    double min_lp = simulation_options_global->MIN_LOGPROB;
    if (!from_catalog) {
        lnM_cond = param;
        sigma_cond = evaluate_sigma(lnM_cond);
    }

    int i, k;
    // set up coordinate grids
    for (i = 0; i < nx; i++) xa[i] = xmin + (xmax - xmin) * ((double)i) / ((double)nx - 1);
    // avoiding floating point errors in final bin due to the hard boundary at Deltac
    xa[nx - 1] = xmax;
    for (k = 0; k < np; k++) {
        pa[k] = min_lp * (1 - (double)k / (double)(np - 1));
    }

    if (!Nhalo_inv_table.allocated) allocate_RGTable2D(nx, np, &Nhalo_inv_table);

    Nhalo_inv_table.x_min = xmin;
    Nhalo_inv_table.x_width = xa[1] - xa[0];
    Nhalo_inv_table.y_min = pa[0];
    Nhalo_inv_table.y_width = pa[1] - pa[0];

#ifdef USE_CUDA
    if (p21_cuda_get_enabled() &&
        uses_interpolation_tables(matter_options_global->USE_INTERPOLATION_TABLES) &&
        Sigma_InterpTable.allocated && dSigmasqdm_InterpTable.allocated) {
        if (p21_cuda_fill_dndm_inverse_table(nx, np, xmin, xmax, lnM_min, growth_out, param,
                                             from_catalog ? 1 : 0, min_lp,
                                             Nhalo_inv_table.z_arr) == 0) {
            LOG_SUPER_DEBUG("Done (CUDA).");
            return;
        }
    }
#endif

#pragma omp parallel num_threads(simulation_options_global->N_THREADS) private(i, k) \
    firstprivate(sigma_cond, lnM_cond)
    {
        double x;
        double norm;
        double lnM_lo, lnM_hi, lnM_guess;
        double delta;
        double M_cond;
        double lnM_init;

        // RF stuff
        int status, iter;
        const gsl_root_fsolver_type *T;
        gsl_root_fsolver *solver;
        gsl_function F;
        struct rf_inv_params params_rf;
        params_rf.growthf = growth_out;

        F.function = &dndm_inv_f;
        F.params = &params_rf;

        T = gsl_root_fsolver_brent;
        solver = gsl_root_fsolver_alloc(T);

#pragma omp for
        for (i = 0; i < nx; i++) {
            x = xa[i];
            // set the condition
            if (from_catalog) {
                lnM_cond = x;
                sigma_cond = evaluate_sigma(lnM_cond);
                // Barrier at descendant mass scaled to progenitor redshift
                delta = get_delta_crit(matter_options_global->HMF, sigma_cond, param) / param *
                        growth_out;
            } else {
                delta = x;
                if (delta > MAX_DELTAC_FRAC * get_delta_crit(matter_options_global->HMF, sigma_cond,
                                                             growth_out)) {
                    for (k = 1; k < np; k++) Nhalo_inv_table.z_arr[i][k] = 1.;
                    continue;
                }
            }

            M_cond = exp(lnM_cond);

            params_rf.M_cond = M_cond;
            params_rf.lnM_cond = lnM_cond;
            params_rf.delta = delta;
            params_rf.sigma = sigma_cond;

            // NOTE: The total number density and collapsed fraction must be
            norm = nhalo_conditional(growth_out, lnM_min, lnM_cond, lnM_cond, sigma_cond, delta, 0);
            // LOG_ULTRA_DEBUG("cond x: %.2e M_min %.2e M_cond %.2e d %.4f D %.2f n %d ==>
            // %.8e",x,exp(lnM_min),exp(lnM_cond),delta,growth_out,i,norm);
            params_rf.rf_norm = norm;

            // if the condition has no halos set the dndm table directly to avoid integration and
            // divide by zero
            if (norm == 0) {
                for (k = 1; k < np - 1; k++) Nhalo_inv_table.z_arr[i][k] = exp(lnM_min) / M_cond;
                continue;
            }

            Nhalo_inv_table.z_arr[i][np - 1] = exp(lnM_min) / M_cond;
            lnM_init = lnM_min;
            for (k = np - 2; k >= 0; k--) {
                iter = 0;
                params_rf.rf_target = pa[k];
                // LOG_ULTRA_DEBUG("Target %.6e",pa[k]);
                gsl_root_fsolver_set(solver, &F, lnM_init, lnM_cond);
                do {
                    iter++;
                    status = gsl_root_fsolver_iterate(solver);
                    lnM_guess = gsl_root_fsolver_root(solver);
                    lnM_lo = gsl_root_fsolver_x_lower(solver);
                    lnM_hi = gsl_root_fsolver_x_upper(solver);
                    status = gsl_root_test_interval(lnM_lo, lnM_hi, rf_tol_abs, rf_tol_rel);

                    // LOG_ULTRA_DEBUG("Current step %d | [%.6e,%.6e] -
                    // %.6e",iter,lnM_lo,lnM_hi,lnM_guess);

                    if (status == GSL_SUCCESS) {
                        lnM_init = lnM_lo;
                        Nhalo_inv_table.z_arr[i][k] = exp(lnM_guess) / M_cond;
                        // LOG_ULTRA_DEBUG("Found (M %.2e d %.2f p %.3e) %.6e -->
                        // %.6e",M_cond,delta,exp(pa[k]),lnM_guess,exp(lnM_guess)/M_cond);
                    }

                } while ((status == GSL_CONTINUE) && (iter < MAX_ITER_RF));
                if (status != GSL_SUCCESS) {
                    LOG_ERROR("gsl RF error occured! %d", status);
                    CATCH_GSL_ERROR(status);
                }
            }
        }
        gsl_root_fsolver_free(solver);
    }
    LOG_SUPER_DEBUG("Done.");
}

double J_integrand(double u, void *params) {
    double gamma1 = *(double *)params;
    return pow((1. + 1. / u / u), gamma1 * 0.5);
}

double integrate_J(double u_res, double gamma1) {
    double result, error, lower_limit, upper_limit;
    gsl_function F;
    double rel_tol = 1e-4;  //<- relative tolerance
    int w_size = 1000;
    gsl_integration_workspace *w = gsl_integration_workspace_alloc(w_size);

    int status;
    F.function = &J_integrand;
    F.params = &gamma1;
    lower_limit = 0.;
    upper_limit = u_res;

    gsl_set_error_handler_off();
    status = gsl_integration_qag(&F, lower_limit, upper_limit, 0, rel_tol, w_size,
                                 GSL_INTEG_GAUSS61, w, &result, &error);

    if (status != 0) {
        LOG_ERROR("gsl integration error occured!");
        LOG_ERROR("J: gamma1 = %.4e u_res = %.4e", gamma1, u_res);
        CATCH_GSL_ERROR(status);
    }

    gsl_integration_workspace_free(w);

    return result;
}

void initialize_j_split_table(int Nbin, double umin, double umax, double gamma1) {
    int i;
    if (!J_split_table.allocated) allocate_RGTable1D(Nbin, &J_split_table);

    J_split_table.x_min = 1e-3;
    J_split_table.x_width = (umax - umin) / ((double)Nbin - 1);

    for (i = 0; i < Nbin; i++) {
        J_split_table.y_arr[i] =
            integrate_J(J_split_table.x_min + i * J_split_table.x_width, gamma1);
    }
}

void free_dndm_tables() {
    free_RGTable2D(&Nhalo_inv_table);
    free_RGTable1D(&Nhalo_table);
    free_RGTable1D(&Fcoll_table);
    free_RGTable1D(&J_split_table);
    if (matter_options_global->SAMPLE_METHOD == SAMPLE_PARTITION) {
        gsl_spline_free(Sigma_inv_table);
#pragma omp parallel num_threads(simulation_options_global->N_THREADS)
        {
            gsl_interp_accel_free(Sigma_inv_table_acc);
        }
    }
}

void free_conditional_tables() {
    free_RGTable1D_f(&fcoll_conditional_table);
    free_RGTable1D_f(&dfcoll_conditional_table);
    free_RGTable1D_f(&SFRD_conditional_table1D_acg);
    free_RGTable2D_f(&SFRD_conditional_table2D_acg);
    free_RGTable2D_f(&SFRD_conditional_table2D_mcg);
    free_RGTable1D_f(&Xray_conditional_table1D_acg);
    free_RGTable2D_f(&Xray_conditional_table2D_acg);
    free_RGTable2D_f(&Xray_conditional_table2D_mcg);
    free_RGTable1D_f(&Nion_conditional_table1D_acg);
    free_RGTable2D_f(&Nion_conditional_table2D_acg);
    free_RGTable2D_f(&Nion_conditional_table2D_mcg);
    free_RGTable2D_f(&Nion_conditional_table2D_acg_prev);
    free_RGTable2D_f(&Nion_conditional_table2D_mcg_prev);
}

void free_unconditional_tables() {
    free_RGTable1D(&SFRD_z_table_acg);
    free_RGTable2D(&SFRD_z_table_mcg);
    free_RGTable1D(&Nion_z_table_acg);
    free_RGTable2D(&Nion_z_table_mcg);
    free_RGTable1D(&fcoll_z_table);
    free_RGTable1D(&Xray_z_table_1D);
    free_RGTable2D(&Xray_z_table_2D);
}

double evaluate_nion_unconditional_acg(double redshift, double log10_mturn_acg,
                                       ScalingConstants *sc) {
    // differences in turnover are handled by table setup
    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        // TODO: at the moment, evaluate_nion_unconditional_acg always uses 1D interpolation table,
        // even though it receives log10_mturn_acg as an input. This is because this function is
        // only used within the scope of SpinTemperatureBox.c, and there is a known issue
        // (https://github.com/21cmfast/21cmFAST/issues/470) that currently prevents us from
        // applying the reionization feedback on the ACG turnover mass in that module.
        // Therefore, log10_mturn_acg that evaluate_nion_unconditional_acg receives now must be the
        // feedback-free turnover mass, which is exactly what we use in contructing the 1D
        // interpolation table (see comment in initialize_nion_unconditional_tables). It is
        // important to remember to allow this function to use 2D interpolation table in the future
        // when issue #470 is fixed!
        return EvaluateRGTable1D(redshift, &Nion_z_table_acg);
    }

    // Currently assuming this is only called in the X-ray/spintemp calculation, this will only
    // affect SOURCE_MODEL==0 and !M_MIN_in_mass and only if the minimum virial
    // temperatures ION_Tvir_min and X_RAY_Tvir_min are different
    double lnMmin = log(minimum_source_mass(redshift, true));
    double lnMmax = log(M_MAX_INTEGRAL);

    ScalingConstants sc_z = evolve_scaling_constants_to_redshift(redshift, sc, false);

    return nion_unconditional_acg(redshift, lnMmin, lnMmax, pow(10., log10_mturn_acg), &sc_z);
}

double evaluate_nion_unconditional_mcg(double redshift, double log10_mturn_acg,
                                       double log10_mturn_mcg, ScalingConstants *sc) {
    // MCGs cannot form if the ACG turnover mass is above the atomic cooling threshold
    // (the multiplication by 1.001 is to avoid floating point issues)
    if (pow(10., log10_mturn_acg) > sc->atomic_cooling_threshold * 1.001) {
        return 0.;
    }

    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        return EvaluateRGTable2D(redshift, log10_mturn_mcg, &Nion_z_table_mcg);
    }
    double lnMmin = log(minimum_source_mass(redshift, true));
    double lnMmax = log(M_MAX_INTEGRAL);

    ScalingConstants sc_z = evolve_scaling_constants_to_redshift(redshift, sc, false);

    return nion_unconditional_mcg(redshift, lnMmin, lnMmax, pow(10., log10_mturn_acg),
                                  pow(10., log10_mturn_mcg), &sc_z);
}

double evaluate_sfrd_unconditional_acg(double redshift, double log10_mturn_acg,
                                       ScalingConstants *sc) {
    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        // TODO: at the moment, evaluate_sfrd_unconditional_acg always uses 1D interpolation table,
        // even though it receives log10_mturn_acg as an input. This is because this function is
        // only used within the scope of SpinTemperatureBox.c, and there is a known issue
        // (https://github.com/21cmfast/21cmFAST/issues/470) that currently prevents us from
        // applying the reionization feedback on the ACG turnover mass in that module.
        // Therefore, log10_mturn_acg that evaluate_sfrd_unconditional_acg receives now must be the
        // feedback-free turnover mass, which is exactly what we use in contructing the 1D
        // interpolation table (see comment in initialize_sfrd_unconditional_tables). It is
        // important to remember to allow this function to use 2D interpolation table in the future
        // when issue #470 is fixed!
        return EvaluateRGTable1D(redshift, &SFRD_z_table_acg);
    }

    // Currently assuming this is only called in the X-ray/spintemp calculation, this will only
    // affect SOURCE_MODEL==0 and !M_MIN_in_mass and only if the minimum virial
    // temperatures ION_Tvir_min and X_RAY_Tvir_min are different
    double lnMmin = log(minimum_source_mass(redshift, true));
    double lnMmax = log(M_MAX_INTEGRAL);

    ScalingConstants sc_z = evolve_scaling_constants_to_redshift(redshift, sc, false);

    return sfrd_unconditional_acg(redshift, lnMmin, lnMmax, pow(10., log10_mturn_acg), &sc_z);
}

double evaluate_sfrd_unconditional_mcg(double redshift, double log10_mturn_acg,
                                       double log10_mturn_mcg, ScalingConstants *sc) {
    // MCGs cannot form if the ACG turnover mass is above the atomic cooling threshold
    // (the multiplication by 1.001 is to avoid floating point issues)
    if (pow(10., log10_mturn_acg) > sc->atomic_cooling_threshold * 1.001) {
        return 0.;
    }
    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        return EvaluateRGTable2D(redshift, log10_mturn_mcg, &SFRD_z_table_mcg);
    }

    double lnMmin = log(minimum_source_mass(redshift, true));
    double lnMmax = log(M_MAX_INTEGRAL);

    ScalingConstants sc_z = evolve_scaling_constants_to_redshift(redshift, sc, false);

    return sfrd_unconditional_mcg(redshift, lnMmin, lnMmax, pow(10., log10_mturn_acg),
                                  pow(10., log10_mturn_mcg), &sc_z);
}

double evaluate_sfrd_conditional_acg(double delta, double log10_mturn_acg, double growthf,
                                     double M_min, double M_max, double M_cond, double sigma_max,
                                     ScalingConstants *sc) {
    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK &&
            source_model_is_mass_dependent(matter_options_global->SOURCE_MODEL))
            return exp(EvaluateRGTable2D_f(delta, log10_mturn_acg, &SFRD_conditional_table2D_acg));
        return exp(EvaluateRGTable1D_f(delta, &SFRD_conditional_table1D_acg));
    }

    return sfrd_conditional_acg(growthf, log(M_min), log(M_max), log(M_cond), sigma_max, delta,
                                pow(10, log10_mturn_acg), sc,
                                astro_options_global->INTEGRATION_METHOD_ACGS);
}

double evaluate_sfrd_conditional_mcg(double delta, double log10_mturn_acg, double log10_mturn_mcg,
                                     double growthf, double M_min, double M_max, double M_cond,
                                     double sigma_max, ScalingConstants *sc) {
    // MCGs cannot form if the ACG turnover mass is above the atomic cooling threshold
    // (the multiplication by 1.001 is to avoid floating point issues)
    if (pow(10., log10_mturn_acg) > sc->atomic_cooling_threshold * 1.001) {
        return 0.;
    }

    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        return exp(EvaluateRGTable2D_f(delta, log10_mturn_mcg, &SFRD_conditional_table2D_mcg));
    }

    return sfrd_conditional_mcg(growthf, log(M_min), log(M_max), log(M_cond), sigma_max, delta,
                                pow(10, log10_mturn_acg), pow(10, log10_mturn_mcg), sc,
                                astro_options_global->INTEGRATION_METHOD_MCGS);
}

double evaluate_nion_conditional_acg(double delta, double log10_mturn_acg, double growthf,
                                     double M_min, double M_max, double M_cond, double sigma_max,
                                     ScalingConstants *sc, bool prev) {
    RGTable2D_f *table = prev ? &Nion_conditional_table2D_acg_prev : &Nion_conditional_table2D_acg;
    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK &&
            source_model_is_mass_dependent(matter_options_global->SOURCE_MODEL))
            return exp(EvaluateRGTable2D_f(delta, log10_mturn_acg, table));
        return exp(EvaluateRGTable1D_f(delta, &Nion_conditional_table1D_acg));
    }

    return nion_conditional_acg(growthf, log(M_min), log(M_max), log(M_cond), sigma_max, delta,
                                pow(10, log10_mturn_acg), sc,
                                astro_options_global->INTEGRATION_METHOD_ACGS);
}

double evaluate_nion_conditional_mcg(double delta, double log10_mturn_acg, double log10_mturn_mcg,
                                     double growthf, double M_min, double M_max, double M_cond,
                                     double sigma_max, ScalingConstants *sc, bool prev) {
    // MCGs cannot form if the ACG turnover mass is above the atomic cooling threshold
    // (the multiplication by 1.001 is to avoid floating point issues)
    if (pow(10., log10_mturn_acg) > sc->atomic_cooling_threshold * 1.001) {
        return 0.;
    }

    RGTable2D_f *table = prev ? &Nion_conditional_table2D_mcg_prev : &Nion_conditional_table2D_mcg;
    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        return exp(EvaluateRGTable2D_f(delta, log10_mturn_mcg, table));
    }

    return nion_conditional_mcg(growthf, log(M_min), log(M_max), log(M_cond), sigma_max, delta,
                                pow(10, log10_mturn_acg), pow(10, log10_mturn_mcg), sc,
                                astro_options_global->INTEGRATION_METHOD_MCGS);
}

double evaluate_xray_emissivity_conditional_acg(double delta, double log10_mturn_acg,
                                                double redshift, double growthf, double M_min,
                                                double M_max, double M_cond, double sigma_max,
                                                ScalingConstants *sc) {
    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK)
            return exp(EvaluateRGTable2D_f(delta, log10_mturn_acg, &Xray_conditional_table2D_acg));
        return exp(EvaluateRGTable1D_f(delta, &Xray_conditional_table1D_acg));
    }

    // TODO: I shouldn't need to pass both redshift and growthf here
    return xray_emissivity_conditional_acg(redshift, growthf, log(M_min), log(M_max), log(M_cond),
                                           sigma_max, delta, pow(10, log10_mturn_acg), sc,
                                           astro_options_global->INTEGRATION_METHOD_ACGS);
}

double evaluate_xray_emissivity_conditional_mcg(double delta, double log10_mturn_acg,
                                                double log10_mturn_mcg, double redshift,
                                                double growthf, double M_min, double M_max,
                                                double M_cond, double sigma_max,
                                                ScalingConstants *sc) {
    // MCGs cannot form if the ACG turnover mass is above the atomic cooling threshold
    // (the multiplication by 1.001 is to avoid floating point issues)
    if (pow(10., log10_mturn_acg) > sc->atomic_cooling_threshold * 1.001) {
        return 0.;
    }

    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        return exp(EvaluateRGTable2D_f(delta, log10_mturn_mcg, &Xray_conditional_table2D_mcg));
    }

    // TODO: I shouldn't need to pass both redshift and growthf here
    return xray_emissivity_conditional_mcg(redshift, growthf, log(M_min), log(M_max), log(M_cond),
                                           sigma_max, delta, pow(10, log10_mturn_acg),
                                           pow(10, log10_mturn_mcg), sc,
                                           astro_options_global->INTEGRATION_METHOD_MCGS);
}

double evaluate_fcoll_conditional_eps(double delta, double growthf, double sigma_min,
                                      double sigma_max) {
    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        return EvaluateRGTable1D_f(delta, &fcoll_conditional_table);
    }

    return fcoll_conditional_eps(growthf, delta, sigma_min, sigma_max);
}
double evaluate_dfcoll_dz_conditional_eps(double delta, double redshift, double sigma_min,
                                          double sigma_max) {
    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        return EvaluateRGTable1D_f(delta, &dfcoll_conditional_table);
    }
    return dfcoll_dz_conditional_eps(redshift, sigma_min, delta, sigma_max);
}

double evaluate_nhalo_conditional(double condition, double growthf, double lnMmin, double lnMmax,
                                  double M_cond, double sigma, double delta) {
    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES))
        return EvaluateRGTable1D(condition, &Nhalo_table);
    return nhalo_conditional(growthf, lnMmin, lnMmax, log(M_cond), sigma, delta, 0);
}

double evaluate_fcoll_conditional(double condition, double growthf, double lnMmin, double lnMmax,
                                  double M_cond, double sigma, double delta) {
    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES))
        return EvaluateRGTable1D(condition, &Fcoll_table);
    return fcoll_conditional(growthf, lnMmin, lnMmax, log(M_cond), sigma, delta, 0);
}

// extrapolation function for log-probability based tables
// NOTE: this is very similar to the EvaluateRGTableX function,
//   it may be worth allowing extrapolation there by simply setting the indices to the min/max
double extrapolate_dNdM_inverse(double condition, double lnp) {
    double x_min = Nhalo_inv_table.x_min;
    double x_width = Nhalo_inv_table.x_width;
    int x_idx = (int)floor((condition - x_min) / x_width);
    double x_table = x_min + x_idx * x_width;
    double interp_point_x = (condition - x_table) / x_width;

    double extrap_point_y =
        (lnp - simulation_options_global->MIN_LOGPROB) / Nhalo_inv_table.y_width;

    // find the log-mass at the edge of the table for this condition
    double xlimit = Nhalo_inv_table.z_arr[x_idx][0] * (interp_point_x) +
                    Nhalo_inv_table.z_arr[x_idx + 1][0] * (1 - interp_point_x);
    double xlimit_m1 = Nhalo_inv_table.z_arr[x_idx][1] * (interp_point_x) +
                       Nhalo_inv_table.z_arr[x_idx + 1][1] * (1 - interp_point_x);

    double result = xlimit + (xlimit_m1 - xlimit) * (extrap_point_y);

    return result;
}

// This one is always a table
double evaluate_nhalo_inverse(double condition, double prob) {
    double lnp = log(prob);
    if (prob == 0 || lnp < simulation_options_global->MIN_LOGPROB)
        lnp = simulation_options_global->MIN_LOGPROB;
    // if(prob < simulation_options_global->MIN_LOGPROB)
    // return extrapolate_dNdM_inverse(condition,lnp);
    return EvaluateRGTable2D(condition, lnp, &Nhalo_inv_table);
}

double evaluate_j_split(double u_res, double gamma1) {
    if (fabs(gamma1) < FRACT_FLOAT_ERR) return u_res;
    // small u approximation
    if (u_res < J_split_table.x_min) return pow(u_res, 1. - gamma1) / (1. - gamma1);
    double u_max = J_split_table.x_min + (J_split_table.n_bin - 1) * J_split_table.x_width;
    // asymptotic expansion
    if (u_res > u_max)
        return J_split_table.y_arr[J_split_table.n_bin - 1] + u_res -
               0.5 * gamma1 * (1. / u_res - 1. / u_max);
    return EvaluateRGTable1D(u_res, &J_split_table);
}

void initialize_sigma_inverse_table() {
    if (!Sigma_InterpTable.allocated) {
        LOG_ERROR("Must construct the sigma table before the inverse table");
        Throw(TableGenerationError);
    }
    int i;
    int n_bin = Sigma_InterpTable.n_bin;

    double xa[n_bin], ya[n_bin];

    Sigma_inv_table = gsl_spline_alloc(gsl_interp_linear, n_bin);
    Sigma_inv_table_acc = gsl_interp_accel_alloc();

    for (i = 0; i < n_bin; i++) {
        xa[i] = Sigma_InterpTable.y_arr[n_bin - i - 1];
        ya[i] = Sigma_InterpTable.x_min + (n_bin - i - 1) * Sigma_InterpTable.x_width;
    }

    gsl_spline_init(Sigma_inv_table, xa, ya, n_bin);
}

double evaluate_sigma_inverse(double sigma) {
    if (!(uses_interpolation_tables(matter_options_global->USE_INTERPOLATION_TABLES))) {
        LOG_ERROR("Cannot currently do sigma inverse without USE_INTERPOLATION_TABLES");
        Throw(ValueError);
    }
    return gsl_spline_eval(Sigma_inv_table, sigma, Sigma_inv_table_acc);
}

void initialize_sigma_tables(float M_min, float M_max) {
    int i;

    if (!Sigma_InterpTable.allocated) allocate_RGTable1D_f(N_MASS_INTERP, &Sigma_InterpTable);
    if (!dSigmasqdm_InterpTable.allocated)
        allocate_RGTable1D_f(N_MASS_INTERP, &dSigmasqdm_InterpTable);

    Sigma_InterpTable.x_min = log(M_min);
    Sigma_InterpTable.x_width = (log(M_max) - log(M_min)) / (N_MASS_INTERP - 1.);
    dSigmasqdm_InterpTable.x_min = log(M_min);
    dSigmasqdm_InterpTable.x_width = (log(M_max) - log(M_min)) / (N_MASS_INTERP - 1.);

#pragma omp parallel private(i) num_threads(simulation_options_global -> N_THREADS)
    {
        float Mass;
#pragma omp for
        for (i = 0; i < N_MASS_INTERP; i++) {
            Mass = exp(Sigma_InterpTable.x_min + i * Sigma_InterpTable.x_width);
            Sigma_InterpTable.y_arr[i] = sigma_z0(Mass);
            dSigmasqdm_InterpTable.y_arr[i] = log10(-dsigmasqdm_z0(Mass));
        }
    }

    for (i = 0; i < N_MASS_INTERP; i++) {
        if (isfinite(Sigma_InterpTable.y_arr[i]) == 0 ||
            isfinite(dSigmasqdm_InterpTable.y_arr[i]) == 0) {
            LOG_ERROR("Detected either an infinite or NaN value in initialize_sigma_tables");
            Throw(TableGenerationError);
        }
    }
}

void free_sigma_tables() {
    free_RGTable1D_f(&Sigma_InterpTable);
    free_RGTable1D_f(&dSigmasqdm_InterpTable);
}

double evaluate_sigma(double lnM) {
    // using log units to make the fast option faster and the slow option slower
    if (uses_interpolation_tables(matter_options_global->USE_INTERPOLATION_TABLES)) {
        return EvaluateRGTable1D_f(lnM, &Sigma_InterpTable);
    }
    return sigma_z0(exp(lnM));
}

double evaluate_dsigma_square_dm(double lnM) {
    // this may be slow, figure out why the dsigmadm table is in log10
    if (uses_interpolation_tables(matter_options_global->USE_INTERPOLATION_TABLES)) {
        return -pow(10., EvaluateRGTable1D_f(lnM, &dSigmasqdm_InterpTable));
    }
    return dsigmasqdm_z0(exp(lnM));
}

void p21_get_conditional_tables(P21ConditionalTables *out) {
    if (!out) return;
    out->sfrd_1d_acg =
        SFRD_conditional_table1D_acg.allocated ? &SFRD_conditional_table1D_acg : NULL;
    out->sfrd_2d_acg =
        SFRD_conditional_table2D_acg.allocated ? &SFRD_conditional_table2D_acg : NULL;
    out->sfrd_2d_mcg =
        SFRD_conditional_table2D_mcg.allocated ? &SFRD_conditional_table2D_mcg : NULL;
    out->xray_1d_acg =
        Xray_conditional_table1D_acg.allocated ? &Xray_conditional_table1D_acg : NULL;
    out->xray_2d_acg =
        Xray_conditional_table2D_acg.allocated ? &Xray_conditional_table2D_acg : NULL;
    out->xray_2d_mcg =
        Xray_conditional_table2D_mcg.allocated ? &Xray_conditional_table2D_mcg : NULL;
    out->nion_1d_acg =
        Nion_conditional_table1D_acg.allocated ? &Nion_conditional_table1D_acg : NULL;
    out->nion_2d_acg =
        Nion_conditional_table2D_acg.allocated ? &Nion_conditional_table2D_acg : NULL;
    out->nion_2d_mcg =
        Nion_conditional_table2D_mcg.allocated ? &Nion_conditional_table2D_mcg : NULL;
    out->nion_2d_acg_prev =
        Nion_conditional_table2D_acg_prev.allocated ? &Nion_conditional_table2D_acg_prev : NULL;
    out->nion_2d_mcg_prev =
        Nion_conditional_table2D_mcg_prev.allocated ? &Nion_conditional_table2D_mcg_prev : NULL;
    out->nhalo_1d = Nhalo_table.allocated ? &Nhalo_table : NULL;
    out->fcoll_1d = Fcoll_table.allocated ? &Fcoll_table : NULL;
}

void p21_get_sampler_tables(P21SamplerTables *out) {
    if (!out) return;
    out->sigma_1d = Sigma_InterpTable.allocated ? &Sigma_InterpTable : NULL;
    out->dsigmasqdm_1d = dSigmasqdm_InterpTable.allocated ? &dSigmasqdm_InterpTable : NULL;
    out->nhalo_1d = Nhalo_table.allocated ? &Nhalo_table : NULL;
    out->fcoll_1d = Fcoll_table.allocated ? &Fcoll_table : NULL;
    out->nhalo_inv_2d = Nhalo_inv_table.allocated ? &Nhalo_inv_table : NULL;
    out->j_split_1d = J_split_table.allocated ? &J_split_table : NULL;
}
