/* This file will contain functions which contain methods to directly calculate integrals from the
 * frontend */
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#include "Constants.h"
#include "InputParameters.h"
#include "Stochasticity.h"
#include "cosmology.h"
#include "hmf.h"
#include "interp_tables.h"
#include "interpolation.h"
#include "logger.h"
#include "scaling_relations.h"

void get_sigma(int n_masses, double *mass_values, double *sigma_out, double *dsigmasqdm_out) {
    int i;
    for (i = 0; i < n_masses; i++) {
        sigma_out[i] = evaluate_sigma(log(mass_values[i]));
        dsigmasqdm_out[i] = evaluate_dsigma_square_dm(log(mass_values[i]));
    }
}

// we normally don't bounds-check the tables since they're hidden in the backend
//  but these functions are exposed to the user pretty directly so we do it here
bool cond_table_out_of_bounds(struct HaloSamplingConstants *consts) {
    return consts->M_cond < simulation_options_global->SAMPLER_MIN_MASS ||
           consts->M_cond > consts->M_max_tables || consts->delta < -1 ||
           consts->delta > MAX_DELTAC_FRAC * get_delta_crit(matter_options_global->HMF,
                                                            consts->sigma_cond, consts->growth_out);
}

// integrates at fixed (set by parameters) mass range for many conditions
void get_condition_integrals(double redshift, double z_prev, int n_conditions, double *cond_values,
                             double *out_n_exp, double *out_m_exp) {
    struct HaloSamplingConstants hs_const_struct;
    // unneccessarily creates the inverse table (a few seconds) but much cleaner this way
    stoc_set_consts_z(&hs_const_struct, redshift, z_prev);

    int i;
    for (i = 0; i < n_conditions; i++) {
        stoc_set_consts_cond(&hs_const_struct, cond_values[i]);
        if (cond_table_out_of_bounds(&hs_const_struct)) {
            out_n_exp[i] = -1.;
            continue;
        }
        out_n_exp[i] = hs_const_struct.expected_N;
        out_m_exp[i] = hs_const_struct.expected_M;
    }
}

// A more flexible form of the function above, but with many mass ranges for outputting tables of
// CHMF integrals
//   Requires extra arguments for the mass limits
void get_halo_chmf_interval(double redshift, double z_prev, int n_conditions, double *cond_values,
                            int n_masslim, double *lnM_lo, double *lnM_hi, double *out_n) {
    // unneccessarily creates tables if flags are set (a few seconds)
    struct HaloSamplingConstants hs_const_struct;
    stoc_set_consts_z(&hs_const_struct, redshift, z_prev);

    int i, j;
    double exp_n_total;
    double buf;
    for (i = 0; i < n_conditions; i++) {
        stoc_set_consts_cond(&hs_const_struct, cond_values[i]);
        for (j = 0; j < n_masslim; j++) {
            buf = nhalo_conditional(hs_const_struct.growth_out, lnM_lo[j], lnM_hi[j],
                                    hs_const_struct.lnM_cond, hs_const_struct.sigma_cond,
                                    hs_const_struct.delta,
                                    0  // QAG
                                    ) *
                  hs_const_struct.M_cond / (RHOcrit * cosmo_params_global->OMm);
            out_n[i * n_masslim + j] = buf;
        }
    }
}

void get_halomass_at_probability(double redshift, double z_prev, int n_conditions,
                                 double *cond_values, double *probabilities, double *out_mass) {
    struct HaloSamplingConstants hs_const_struct;
    stoc_set_consts_z(&hs_const_struct, redshift, z_prev);

    int i;
    bool out_of_bounds;
    for (i = 0; i < n_conditions; i++) {
        stoc_set_consts_cond(&hs_const_struct, cond_values[i]);
        out_of_bounds = cond_table_out_of_bounds(&hs_const_struct);
        out_of_bounds = out_of_bounds || probabilities[i] < 0 || probabilities[i] > 1;
        if (out_of_bounds)
            out_mass[i] = -1;  // mark invalid
        else
            out_mass[i] = evaluate_nhalo_inverse(hs_const_struct.cond_val, probabilities[i]) *
                          hs_const_struct.M_cond;
    }
}

void get_unconditional_sfrd(int n_redshift, double *redshifts, double *log10_turnovers_acg,
                            double *log10_turnovers_mcg, double *out_sfrd_acg,
                            double *out_sfrd_mcg) {
    ScalingConstants sc;
    set_scaling_constants(redshifts[0], &sc, false);

    int i;
    double z_min = simulation_options_global->Z_HEAT_MAX;
    double z_max = 0.;

    for (i = 0; i < n_redshift; i++) {
        if (redshifts[i] < z_min) z_min = redshifts[i];
        if (redshifts[i] > z_max) z_max = redshifts[i];
    }

    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        initialize_sfrd_unconditional_tables(zpp_interp_points_SFR, z_min, z_max + 0.01, &sc);
    }

    ScalingConstants sc_z;
    for (i = 0; i < n_redshift; i++) {
        // the atomic cooling threshold depends on redshift
        sc_z = evolve_scaling_constants_to_redshift(redshifts[i], &sc, false);
        out_sfrd_acg[i] =
            evaluate_sfrd_unconditional_acg(redshifts[i], log10_turnovers_acg[i], &sc_z);
        if (astro_options_global->USE_MCGS) {
            out_sfrd_mcg[i] = evaluate_sfrd_unconditional_mcg(redshifts[i], log10_turnovers_acg[i],
                                                              log10_turnovers_mcg[i], &sc_z);
        }
    }
}

void get_unconditional_nion(int n_redshift, double *redshifts, double *log10_turnovers_acg,
                            double *log10_turnovers_mcg, double *out_nion_acg,
                            double *out_nion_mcg) {
    ScalingConstants sc;
    set_scaling_constants(redshifts[0], &sc, false);

    int i;
    double z_min = simulation_options_global->Z_HEAT_MAX;
    double z_max = 0.;
    for (i = 0; i < n_redshift; i++) {
        if (redshifts[i] < z_min) z_min = redshifts[i];
        if (redshifts[i] > z_max) z_max = redshifts[i];
    }

    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        initialize_nion_unconditional_tables(zpp_interp_points_SFR, z_min, z_max + 0.01, &sc);
    }
    ScalingConstants sc_z;
    for (i = 0; i < n_redshift; i++) {
        // the atomic cooling threshold depends on redshift
        sc_z = evolve_scaling_constants_to_redshift(redshifts[i], &sc, false);
        out_nion_acg[i] =
            evaluate_nion_unconditional_acg(redshifts[i], log10_turnovers_acg[i], &sc_z);
        if (astro_options_global->USE_MCGS)
            out_nion_mcg[i] = evaluate_nion_unconditional_mcg(redshifts[i], log10_turnovers_acg[i],
                                                              log10_turnovers_mcg[i], &sc_z);
    }
}

void get_conditional_fcoll_eps(double redshift, double R, int n_densities, double *densities,
                               double *out_fcoll, double *out_dfcoll) {
    double M_min = minimum_source_mass(redshift, true);
    double sigma_min = evaluate_sigma(log(M_min));
    double sigma_cond = evaluate_sigma(log(RtoM(R)));
    double growthf = dicke(redshift);

    LOG_DEBUG("db F R = %.3e M = %.3e s = %.3e", R, RtoM(R), sigma_cond);

    int i;
    double min_dens = 10;
    double max_dens = -10;
    double dens;
    for (i = 0; i < n_densities; i++) {
        dens = densities[i];
        if (dens < min_dens) min_dens = dens;
        if (dens > max_dens) max_dens = dens;
    }
    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        initialize_fcoll_conditional_eps_tables(min_dens, max_dens + 0.01, redshift, growthf,
                                                sigma_min, sigma_cond);
    }
    LOG_DEBUG("Done tables");

    for (i = 0; i < n_densities; i++) {
        out_fcoll[i] = evaluate_fcoll_conditional_eps(densities[i], growthf, sigma_min, sigma_cond);
        out_dfcoll[i] =
            evaluate_dfcoll_dz_conditional_eps(densities[i], redshift, sigma_min, sigma_cond);
    }
}

void get_conditional_sfrd(double redshift, double R, int n_densities, double *densities,
                          double log10_mturn_acg, double log10_mturn_mcg, double *out_sfrd_acg,
                          double *out_sfrd_mcg) {
    double M_min = minimum_source_mass(redshift, true);
    double M_cond = RtoM(R);
    double sigma_cond = evaluate_sigma(log(M_cond));
    double growthf = dicke(redshift);

    if (astro_options_global->INTEGRATION_METHOD_ACGS == INTEGRATION_METHOD_GAUSS_LEGENDRE ||
        (astro_options_global->USE_MCGS &&
         astro_options_global->INTEGRATION_METHOD_MCGS == INTEGRATION_METHOD_GAUSS_LEGENDRE))
        initialise_GL(log(M_min), log(M_cond));

    ScalingConstants sc;
    set_scaling_constants(redshift, &sc, false);

    int i;
    double min_dens = -1;
    double max_dens = 10;
    double dens;

    for (i = 0; i < n_densities; i++) {
        dens = densities[i];
        if (dens < min_dens) min_dens = dens;
        if (dens > max_dens) max_dens = dens;
    }

    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        initialize_sfrd_conditional_tables(redshift, min_dens, max_dens, M_min, M_cond, M_cond,
                                           &sc);
    }
    for (i = 0; i < n_densities; i++) {
        out_sfrd_acg[i] = evaluate_sfrd_conditional_acg(densities[i], log10_mturn_acg, growthf,
                                                        M_min, M_cond, M_cond, sigma_cond, &sc);
        if (astro_options_global->USE_MCGS) {
            out_sfrd_mcg[i] =
                evaluate_sfrd_conditional_mcg(densities[i], log10_mturn_acg, log10_mturn_mcg,
                                              growthf, M_min, M_cond, M_cond, sigma_cond, &sc);
        }
    }
}

void get_conditional_nion(double redshift, double R, int n_densities, double *densities,
                          double log10_mturn_acg, double log10_mturn_mcg, double *out_nion_acg,
                          double *out_nion_mcg) {
    double M_min = minimum_source_mass(redshift, true);
    double M_cond = RtoM(R);
    double sigma_cond = evaluate_sigma(log(M_cond));
    double growthf = dicke(redshift);

    if (astro_options_global->INTEGRATION_METHOD_ACGS == INTEGRATION_METHOD_GAUSS_LEGENDRE ||
        (astro_options_global->USE_MCGS &&
         astro_options_global->INTEGRATION_METHOD_MCGS == INTEGRATION_METHOD_GAUSS_LEGENDRE))
        initialise_GL(log(M_min), log(M_cond));

    ScalingConstants sc;
    set_scaling_constants(redshift, &sc, false);

    int i;
    double min_dens = -1;
    double max_dens = 10;
    double dens;
    for (i = 0; i < n_densities; i++) {
        dens = densities[i];
        if (dens < min_dens) min_dens = dens;
        if (dens > max_dens) max_dens = dens;
    }

    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        initialize_nion_conditional_tables(redshift, min_dens, max_dens, M_min, M_cond, M_cond, &sc,
                                           false);
    }
    for (i = 0; i < n_densities; i++)
        out_nion_acg[i] = evaluate_nion_conditional_acg(
            densities[i], log10_mturn_acg, growthf, M_min, M_cond, M_cond, sigma_cond, &sc, false);
    if (astro_options_global->USE_MCGS) {
        for (i = 0; i < n_densities; i++)
            out_nion_mcg[i] = evaluate_nion_conditional_mcg(densities[i], log10_mturn_acg,
                                                            log10_mturn_mcg, growthf, M_min, M_cond,
                                                            M_cond, sigma_cond, &sc, false);
    }
}

void get_conditional_xray_emissivity(double redshift, double R, int n_densities, double *densities,
                                     double log10_mturn_acg, double log10_mturn_mcg,
                                     double *out_xray) {
    double M_min = minimum_source_mass(redshift, true);
    double M_cond = RtoM(R);
    double sigma_cond = evaluate_sigma(log(M_cond));
    double growthf = dicke(redshift);

    if (astro_options_global->INTEGRATION_METHOD_ACGS == INTEGRATION_METHOD_GAUSS_LEGENDRE ||
        (astro_options_global->USE_MCGS &&
         astro_options_global->INTEGRATION_METHOD_MCGS == INTEGRATION_METHOD_GAUSS_LEGENDRE))
        initialise_GL(log(M_min), log(M_cond));

    ScalingConstants sc;
    set_scaling_constants(redshift, &sc, false);

    int i;
    double min_dens = -1;
    double max_dens = 10;
    double dens;
    double xray_integral_acg, xray_integral_mcg;
    for (i = 0; i < n_densities; i++) {
        dens = densities[i];
        if (dens < min_dens) min_dens = dens;
        if (dens > max_dens) max_dens = dens;
    }

    double xray_factor_acg = 1e38;
    double xray_factor_mcg = 1e38;
    if (!astro_options_global->USE_METALLICITY) {
        xray_factor_acg *= sc.lx_over_sfr_acg;
        xray_factor_mcg *= sc.lx_over_sfr_mcg;
    }

    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        if (astro_options_global->USE_METALLICITY) {
            initialize_xray_emissivity_conditional_tables(redshift, min_dens, max_dens, M_min,
                                                          M_cond, M_cond, &sc);
        } else {
            initialize_sfrd_conditional_tables(redshift, min_dens, max_dens, M_min, M_cond, M_cond,
                                               &sc);
        }
    }
    for (i = 0; i < n_densities; i++) {
        if (astro_options_global->USE_METALLICITY) {
            xray_integral_acg = evaluate_xray_emissivity_conditional_acg(
                densities[i], log10_mturn_acg, redshift, growthf, M_min, M_cond, M_cond, sigma_cond,
                &sc);
        } else {
            xray_integral_acg = evaluate_sfrd_conditional_acg(
                densities[i], log10_mturn_acg, growthf, M_min, M_cond, M_cond, sigma_cond, &sc);
        }
        out_xray[i] = xray_factor_acg * xray_integral_acg;
        if (astro_options_global->USE_MCGS) {
            if (astro_options_global->USE_METALLICITY) {
                xray_integral_mcg = evaluate_xray_emissivity_conditional_mcg(
                    densities[i], log10_mturn_acg, log10_mturn_mcg, redshift, growthf, M_min,
                    M_cond, M_cond, sigma_cond, &sc);
            } else {
                xray_integral_mcg =
                    evaluate_sfrd_conditional_mcg(densities[i], log10_mturn_acg, log10_mturn_mcg,
                                                  growthf, M_min, M_cond, M_cond, sigma_cond, &sc);
            }
            out_xray[i] += xray_factor_mcg * xray_integral_mcg;
        }
    }
}
