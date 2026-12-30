
/* This file contains integrals and integrands of the halo mass function for the source
 * distributions */
#include "hmf.h"

#include <gsl/gsl_errno.h>
#include <gsl/gsl_integration.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#include "Constants.h"
#include "InputParameters.h"
#include "cexcept.h"
#include "cosmology.h"
#include "exceptions.h"
#include "interp_tables.h"
#include "logger.h"
#include "scaling_relations.h"

#define EPS2 3.0e-11  // small number limit for GL integration

// Universal FOF HMF (Watson et al. 2013)
#define Watson_A (0.282)      // Watson FOF HMF, A parameter (Watson et al. 2013)
#define Watson_alpha (2.163)  // Watson FOF HMF, alpha parameter (Watson et al. 2013)
#define Watson_beta (1.406)   // Watson FOF HMF, beta parameter (Watson et al. 2013)
#define Watson_gamma (1.210)  // Watson FOF HMF, gamma parameter (Watson et al. 2013)

// Universal FOF HMF with redshift evolution (Watson et al. 2013)
#define Watson_A_z_1 (0.990)  // Watson FOF HMF, normalisation of A_z parameter (Watson et al. 2013)
#define Watson_A_z_2 (-3.216)  // Watson FOF HMF, power law of A_z parameter (Watson et al. 2013)
#define Watson_A_z_3 (0.074)   // Watson FOF HMF, offset of A_z parameter (Watson et al. 2013)
// Watson FOF HMF, normalisation of alpha_z parameter (Watson et al. 2013)
#define Watson_alpha_z_1 (5.907)
// Watson FOF HMF, power law of alpha_z parameter (Watson et al. 2013)
#define Watson_alpha_z_2 (-3.058)
#define Watson_alpha_z_3 (2.349)  // Watson FOF HMF, offset of beta_z parameter (Watson et al. 2013)
// Watson FOF HMF, normalisation of beta_z parameter (Watson et al. 2013)
#define Watson_beta_z_1 (3.136)
// Watson FOF HMF, power law of beta_z parameter (Watson et al. 2013)
#define Watson_beta_z_2 (-3.599)
#define Watson_beta_z_3 (2.344)  // Watson FOF HMF, offset of beta_z parameter (Watson et al. 2013)
#define Watson_gamma_z (1.318)   // Watson FOF HMF, gamma parameter (Watson et al. 2013)

// SHETH-TORMEN PARAMETERS
// For the Barrier
#define JENKINS_a (0.73)  // Jenkins+01, SMT has 0.707
#define JENKINS_b (0.34)  // Jenkins+01 fit from Barkana+01, SMT has 0.5
#define JENKINS_c (0.81)  // Jenkins+01 from from Barkana+01, SMT has 0.6

#define SHETH_b_DEXM \
    (0.15)  // Sheth-Tormen b parameter found to match the ST mass function using DexM
#define SHETH_c_DEXM \
    (0.05)  // Sheth-Tormen c parameter found to match the ST mass function using DexM

// For the HMF
#define SHETH_a (0.73)   // Sheth and Tormen a parameter (from Jenkins et al. 2001)
#define SHETH_p (0.175)  // Sheth and Tormen p parameter (from Jenkins et al. 2001)
#define SHETH_A (0.353)  // Sheth and Tormen A parameter (from Jenkins et al. 2001)

// Reed 2007 (arXiv:0607150) parameters
#define REED07_A (0.3222)
#define REED07_p (0.3)
#define REED07_a (0.764)
#define REED07_c (1.08)
#define REED07_G1_CENTER (0.4)
#define REED07_G1_WIDTH (0.6)
#define REED07_G2_CENTER (0.75)
#define REED07_G2_WIDTH (0.2)

// Yung et al. 2024 (arXiv:2304.04348) parameters for physical units (Msun, Mpc^-3 dex^-1)
#define YUNG24_A_0 (0.13765772)
#define YUNG24_A_1 (-0.01003821)
#define YUNG24_A_2 (0.00102964)
#define YUNG24_a_0 (1.06641384)
#define YUNG24_a_1 (0.02475576)
#define YUNG24_a_2 (-0.00283342)
#define YUNG24_b_0 (4.86693806)
#define YUNG24_b_1 (0.09212356)
#define YUNG24_b_2 (-0.01426283)
#define YUNG24_c_0 (1.19837952)
#define YUNG24_c_1 (-0.00142967)
#define YUNG24_c_2 (-0.00033074)

// Gauss-Legendre integration constants
#define NGL_INT 100  // 100
// These arrays hold the points and weights for the Gauss-Legendre integration routine
//(JD) Since these were always malloc'd one at a time with fixed length ~100, I've changed them to
// fixed-length arrays

// Gauss-Legendre does poorly at high delta, switch to GSL-QAG here
// TODO: define a fraction (90%?) of the barrier rather than a fixed number
#define CRIT_DENS_TRANSITION (1.2)

// parameters for the M(sigma) power-law relation for FAST_FCOLL_TABLES
#define MPIVOT1 (double)(1.5e9)  // pivot masses
#define MPIVOT2 (double)(5.3e5)
#define AINDEX1 (double)(9.0)   // power-law index of nu(M) between MPIVOT1 and infinite
#define AINDEX2 (double)(13.6)  // power-law index of nu(M) between MPIVOT2 and MPIVOT1
#define AINDEX3 (double)(21.0)  // power-law index of nu(M) between 0 and MPIVOT2

static double xi_GL[NGL_INT + 1], wi_GL[NGL_INT + 1];
static double GL_limit[2] = {0};

// Parameters used for gsl integral on the mass function
struct parameters_gsl_MF_integrals {
    // parameters for all MF integrals
    double redshift;
    double growthf;
    int HMF;

    // Conditional parameters
    double sigma_cond;
    double delta;

    // SFR additions
    double Mturn_acg;
    double f_star_norm;
    double alpha_star;
    double Mlim_star;

    // Nion additions
    double f_esc_norm;
    double alpha_esc;
    double Mlim_esc;

    // Minihalo additions
    double Mturn_mcg;
    double Mturn_upper;

    // X-ray additions
    double lx_over_sfr_norm;
    double sfr_timescale;

    // needed for FAST_FCOLL gamma approximations
    int gamma_type;
};

/* sheth correction to delta crit */
double sheth_delc_dexm(double del, double sig) {
    return sqrt(SHETH_a) * del *
           (1. + SHETH_b_DEXM * pow(sig * sig / (SHETH_a * del * del), SHETH_c_DEXM));
}

/*DexM uses a fit to this barrier to acheive MF similar to ST, Here I use the fixed version for the
 * sampler*/
// NOTE: if I made this a table it would save a pow call per condition in the sampler
double sheth_delc_fixed(double del, double sig) {
    return sqrt(JENKINS_a) * del *
           (1. + JENKINS_b * pow(sig * sig / (JENKINS_a * del * del), JENKINS_c));
}

double effective_spectral_index(double lnM) {
    double sigma, dsigmasqdm, dlnsdlnm;
    sigma = evaluate_sigma(lnM);
    dsigmasqdm = evaluate_dsigma_square_dm(lnM);
    dlnsdlnm = -exp(lnM) * dsigmasqdm / (2. * sigma * sigma);

    return -3. * (2. * dlnsdlnm + 1.);
}

// Get the relevant excursion set barrier density given the user-specified HMF
double get_delta_crit(int HMF, double sigma, double growthf) {
    if (HMF == HMF_DELOS) return physconst.delta_c_delos;
    if (HMF == HMF_ST) return sheth_delc_fixed(physconst.delta_c_sph / growthf, sigma) * growthf;

    return physconst.delta_c_sph;
}

// Mo & White 1996 fit
double euler_to_lagrangian_delta(double delta) {
    double dp1 = delta + 1;
    return -1.35 * pow(dp1, -2. / 3.) + 0.78785 * pow(dp1, -0.58661) - 1.12431 * pow(dp1, -0.5) +
           1.68647;
}

////MASS FUNCTIONS BELOW//////
/*
Unconditional Mass function from Delos 2023 (https://arxiv.org/pdf/2311.17986.pdf)
Matches well with N-bodies (M200), has a corresponding Conditional Mass Function (below) and
an excursion set method. Hence can be consistently used throughout the Halo Finder, Halo Sampler
And radiation. The mass functions are based off a constant barrier delta = 1.5 and a top-hat window
function
*/
double dNdlnM_Delos(double growthf, double lnM) {
    double dfdnu, dsigmadm, sigma, sigma_inv, dfdM;
    double nu;
    // hardcoded for now
    const double coeff_nu = 0.519;
    const double index_nu = 0.582;
    const double exp_factor = -0.469;

    sigma = evaluate_sigma(lnM);
    sigma_inv = 1 / sigma;
    dsigmadm = evaluate_dsigma_square_dm(lnM) * (0.5 * sigma_inv);  // d(s^2)/dm z0 to dsdm

    nu = physconst.delta_c_delos * sigma_inv / growthf;

    dfdnu = coeff_nu * pow(nu, index_nu) * exp(exp_factor * nu * nu);
    dfdM = dfdnu * fabs(dsigmadm) * sigma_inv;

    // NOTE: dfdM == constants*dNdlnM
    return dfdM;
}

double dNdlnM_conditional_Delos(double growthf, double lnM, double delta_cond, double sigma_cond) {
    double dfdnu, dsigmadm, sigma, sigdiff_inv, dfdM;
    double nu;
    // hardcoded for now
    const double coeff_nu = 0.519;
    const double index_nu = 0.582;
    const double exp_factor = -0.469;

    sigma = evaluate_sigma(lnM);
    if (sigma < sigma_cond) return 0.;
    dsigmadm = evaluate_dsigma_square_dm(lnM) * 0.5;  // d(s^2)/dm to s*dsdm
    sigdiff_inv = sigma == sigma_cond ? 1e6 : 1 / (sigma * sigma - sigma_cond * sigma_cond);

    nu = (physconst.delta_c_delos - delta_cond) * sqrt(sigdiff_inv) / growthf;

    dfdnu = coeff_nu * pow(nu, index_nu) * exp(exp_factor * nu * nu);
    dfdM = dfdnu * fabs(dsigmadm) * sigdiff_inv;

    // NOTE: dfdM == constants*dNdlnM
    return dfdM;
}

// Sheth Tormen 2002 fit for the CMF, while the moving barrier does not allow for a simple
// rescaling, it has been found That a taylor expansion of the barrier shape around the point of
// interest well approximates the simulations
double st_taylor_factor(double sig, double sig_cond, double growthf, double *zeroth_order) {
    int i;
    double a = JENKINS_a;
    double alpha = JENKINS_c;  // fixed instead of SHETH_c_DEXM bc of DexM corrections
    double beta = JENKINS_b;   // fixed instead of SHETH_b_DEXM

    double del = physconst.delta_c_sph / growthf;

    double sigsq = sig * sig;
    double sigsq_inv = 1. / sigsq;
    double sigcsq = sig_cond * sig_cond;
    double sigdiff = sig == sig_cond ? 1e-6 : sigsq - sigcsq;

    // This array cumulatively builds the taylor series terms
    // sigdiff^n / n! * df/dsigma (polynomial w alpha)
    double t_array[6];
    t_array[0] = 1.;
    for (i = 1; i < 6; i++)
        t_array[i] = t_array[i - 1] * (-sigdiff) / i * (alpha - i + 1) * sigsq_inv;

    // Sum small to large
    double result = 0.;
    for (i = 5; i >= 0; i--) {
        result += t_array[i];
    }

    double prefactor_1 = sqrt(a) * del;
    double prefactor_2 = beta * pow(sigsq_inv * (a * del * del), -alpha);

    result = prefactor_1 * (1 + prefactor_2 * result);
    *zeroth_order =
        prefactor_1 * (1 + prefactor_2);  // 0th order term gives the barrier for efficiency
    return result;
}

// CMF Corresponding to the Sheth Mo Tormen HMF (Sheth+ 2002)
double dNdM_conditional_ST(double growthf, double lnM, double delta_cond, double sigma_cond) {
    double sigma1, dsigmasqdm, Barrier, factor, sigdiff_inv, result;
    double delta_0 = delta_cond / growthf;
    sigma1 = evaluate_sigma(lnM);
    dsigmasqdm = evaluate_dsigma_square_dm(lnM);
    if (sigma1 < sigma_cond) return 0.;

    factor = st_taylor_factor(sigma1, sigma_cond, growthf, &Barrier) - delta_0;

    sigdiff_inv = sigma1 == sigma_cond ? 1e6 : 1 / (sigma1 * sigma1 - sigma_cond * sigma_cond);

    result = -dsigmasqdm * factor * pow(sigdiff_inv, 1.5) *
             exp(-(Barrier - delta_0) * (Barrier - delta_0) * 0.5 * (sigdiff_inv)) /
             sqrt(2. * M_PI);
    return result;
}

/*
 FUNCTION dNdM_st(z, M)
 Computes the Press_schechter mass function with Sheth-Torman correction for ellipsoidal collapse at
 redshift z, and dark matter halo mass M (in solar masses). Moving barrier B(z,sigma) and sharp-k
 window functino

 Uses interpolated sigma and dsigmadm to be computed faster. Necessary for mass-dependent ionising
 efficiencies.

 The return value is the number density per unit mass of halos in the mass range M to M+dM in units
 of: comoving Mpc^-3 Msun^-1

 Reference: Sheth, Mo, Torman 2001
 */
double dNdlnM_st(double growthf, double lnM) {
    double sigma, dsigmadm, nuhat;
    sigma = evaluate_sigma(lnM);
    dsigmadm = evaluate_dsigma_square_dm(lnM);

    sigma = sigma * growthf;
    dsigmadm = dsigmadm * (growthf * growthf / (2. * sigma));

    nuhat = sqrt(SHETH_a) * physconst.delta_c_sph / sigma;

    return -(dsigmadm / sigma) * sqrt(2. / M_PI) * SHETH_A * (1 + pow(nuhat, -2 * SHETH_p)) *
           nuhat * exp(-nuhat * nuhat / 2.0);
}

// Conditional Extended Press-Schechter Mass function, with constant barrier delta=1.682 and sharp-k
// window function
double dNdM_conditional_EPS(double growthf, double lnM, double delta_cond, double sigma_cond) {
    double sigma1, dsigmasqdm, sigdiff_inv, del;

    sigma1 = evaluate_sigma(lnM);
    dsigmasqdm = evaluate_dsigma_square_dm(lnM);

    // limit setting
    if (sigma1 < sigma_cond) return 0.;
    sigdiff_inv = sigma1 == sigma_cond ? 1e6 : 1 / (sigma1 * sigma1 - sigma_cond * sigma_cond);
    del = (physconst.delta_c_sph - delta_cond) / growthf;

    return -del * dsigmasqdm * pow(sigdiff_inv, 1.5) * exp(-del * del * 0.5 * sigdiff_inv) /
           sqrt(2. * M_PI);
}

/*
 FUNCTION dNdM(growthf, M)
 Computes the Press_schechter mass function at
 redshift z (using the growth factor), and dark matter halo mass M (in solar masses).

 Uses interpolated sigma and dsigmadm to be computed faster. Necessary for mass-dependent ionising
 efficiencies.

 The return value is the number density per unit mass of halos in the mass range M to M+dM in units
 of: comoving Mpc^-3 Msun^-1

 Reference: Padmanabhan, pg. 214
 */
double dNdlnM_PS(double growthf, double lnM) {
    double sigma, dsigmadm;

    sigma = evaluate_sigma(lnM);
    dsigmadm = evaluate_dsigma_square_dm(lnM);

    sigma = sigma * growthf;
    dsigmadm = dsigmadm * (growthf * growthf / (2. * sigma));
    return -sqrt(2 / M_PI) * (physconst.delta_c_sph / (sigma * sigma)) * dsigmadm *
           exp(-(physconst.delta_c_sph * physconst.delta_c_sph) / (2 * sigma * sigma));
}

// The below mass functions do not have a CMF given
/*
 FUNCTION dNdM_WatsonFOF(z, M)
 Computes the Press_schechter mass function with Warren et al. 2011 correction for ellipsoidal
 collapse at redshift z, and dark matter halo mass M (in solar masses).

 The Universial FOF function (Eq. 12) of Watson et al. 2013

 The return value is the number density per unit mass of halos in the mass range M to M+dM in units
 of: comoving Mpc^-3 Msun^-1

 Reference: Watson et al. 2013
 */
double dNdlnM_WatsonFOF(double growthf, double lnM) {
    double sigma, dsigmadm, f_sigma;

    sigma = evaluate_sigma(lnM);
    dsigmadm = evaluate_dsigma_square_dm(lnM);

    sigma = sigma * growthf;
    dsigmadm = dsigmadm * (growthf * growthf / (2. * sigma));

    f_sigma = Watson_A * (pow(Watson_beta / sigma, Watson_alpha) + 1.) *
              exp(-Watson_gamma / (sigma * sigma));

    return -(dsigmadm / sigma) * f_sigma;
}

/*
 FUNCTION dNdM_WatsonFOF_z(z, M)
 Computes the Press_schechter mass function with Warren et al. 2011 correction for ellipsoidal
 collapse at redshift z, and dark matter halo mass M (in solar masses).

 The Universial FOF function, with redshift evolution (Eq. 12 - 15) of Watson et al. 2013.

 The return value is the number density per unit mass of halos in the mass range M to M+dM in units
 of: comoving Mpc^-3 Msun^-1

 Reference: Watson et al. 2013
 */
double dNdlnM_WatsonFOF_z(double z, double growthf, double lnM) {
    double sigma, dsigmadm, A_z, alpha_z, beta_z, Omega_m_z, f_sigma;

    sigma = evaluate_sigma(lnM);
    dsigmadm = evaluate_dsigma_square_dm(lnM);

    sigma = sigma * growthf;
    dsigmadm = dsigmadm * (growthf * growthf / (2. * sigma));

    Omega_m_z = (cosmo_params_global->OMm) * pow(1. + z, 3.) /
                ((cosmo_params_global->OMl) + (cosmo_params_global->OMm) * pow(1. + z, 3.) +
                 (cosmo_params_global->OMr) * pow(1. + z, 4.));

    A_z = Omega_m_z * (Watson_A_z_1 * pow(1. + z, Watson_A_z_2) + Watson_A_z_3);
    alpha_z = Omega_m_z * (Watson_alpha_z_1 * pow(1. + z, Watson_alpha_z_2) + Watson_alpha_z_3);
    beta_z = Omega_m_z * (Watson_beta_z_1 * pow(1. + z, Watson_beta_z_2) + Watson_beta_z_3);

    f_sigma = A_z * (pow(beta_z / sigma, alpha_z) + 1.) * exp(-Watson_gamma_z / (sigma * sigma));

    return -(dsigmadm / sigma) * f_sigma;
}

// Reed et al. 2007 halo mass function fit (arXiv:0607150)
double dNdlnM_Reed07(double growthf, double lnM) {
    double sigma, sigma_z, dsigmadm, neff, nu, lnsigma, G_1, G_2, f_sigma, a_prefac;

    sigma = evaluate_sigma(lnM);
    dsigmadm = evaluate_dsigma_square_dm(lnM);
    sigma_z = sigma * growthf;
    dsigmadm = dsigmadm * (growthf * growthf / (2. * sigma_z));
    neff = effective_spectral_index(lnM);
    nu = physconst.delta_c_sph / sigma_z;
    lnsigma = -log(sigma_z);
    G_1 = exp(-pow(lnsigma - REED07_G1_CENTER, 2) / (2. * REED07_G1_WIDTH * REED07_G1_WIDTH));
    G_2 = exp(-pow(lnsigma - REED07_G2_CENTER, 2) / (2. * REED07_G2_WIDTH * REED07_G2_WIDTH));
    a_prefac = REED07_a / REED07_c;

    f_sigma = REED07_A * sqrt(2. * a_prefac / M_PI) *
              (1. + pow(1. / (a_prefac * nu * nu), REED07_p) + 0.6 * G_1 + 0.4 * G_2) * nu *
              exp(-REED07_c * a_prefac * nu * nu / 2. - 0.03 * pow(nu, 0.6) / pow(neff + 3., 2));

    return -(dsigmadm / sigma_z) * f_sigma;
}

// Yung et al. 2024 halo mass function fit (arXiv:2304.04348)
double dNdlnM_Yung24(double z, double growthf, double lnM) {
    double sigma, sigma_z, dsigmadm, A_z, a_z, b_z, c_z, f_sigma;

    sigma = evaluate_sigma(lnM);
    dsigmadm = evaluate_dsigma_square_dm(lnM);
    sigma_z = sigma * growthf;
    dsigmadm = dsigmadm * (growthf * growthf / (2. * sigma_z));

    A_z = YUNG24_A_0 + YUNG24_A_1 * z + YUNG24_A_2 * z * z;
    a_z = YUNG24_a_0 + YUNG24_a_1 * z + YUNG24_a_2 * z * z;
    b_z = YUNG24_b_0 + YUNG24_b_1 * z + YUNG24_b_2 * z * z;
    c_z = YUNG24_c_0 + YUNG24_c_1 * z + YUNG24_c_2 * z * z;

    f_sigma = A_z * (pow(sigma_z / b_z, -a_z) + 1.) * exp(-c_z / (sigma_z * sigma_z));

    return -(dsigmadm / sigma_z) * f_sigma;
}

// Halo property helper functions for HMF integrals
// scaling relation for M_halo --> n_ion used in integrands
double nion_fraction_acg(double lnM, void *param_struct) {
    struct parameters_gsl_MF_integrals p = *(struct parameters_gsl_MF_integrals *)param_struct;
    double Fstar = log_scaling_PL_limit(lnM, p.f_star_norm, p.alpha_star, 10 * M_LN10, p.Mlim_star);
    double Fesc = log_scaling_PL_limit(lnM, p.f_esc_norm, p.alpha_esc, 10 * M_LN10, p.Mlim_esc);

    return exp(Fstar + Fesc - p.Mturn_acg / exp(lnM) + lnM);
}

double nion_fraction_mcg(double lnM, void *param_struct) {
    struct parameters_gsl_MF_integrals p = *(struct parameters_gsl_MF_integrals *)param_struct;
    double Fstar = log_scaling_PL_limit(lnM, p.f_star_norm, p.alpha_star, 7 * M_LN10, p.Mlim_star);
    double Fesc = log_scaling_PL_limit(lnM, p.f_esc_norm, p.alpha_esc, 7 * M_LN10, p.Mlim_esc);
    double M = exp(lnM);

    return exp(Fstar + Fesc - M / p.Mturn_upper - p.Mturn_mcg / M + lnM);
}

// Due to the log(1+Mstar) in the metallicity, this is hard to simplify into log-space
//   As a result this will be slower, and is currently used only for integrals in EmissivityFields
//   below the sampler mass.
double xray_fraction_doublePL_acg(double lnM, void *param_struct) {
    struct parameters_gsl_MF_integrals p = *(struct parameters_gsl_MF_integrals *)param_struct;
    double M = exp(lnM);
    double Fstar =
        exp(log_scaling_PL_limit(lnM, p.f_star_norm, p.alpha_star, 10 * M_LN10, p.Mlim_star) -
            p.Mturn_acg / M + p.f_star_norm);

    double stellar_mass = M * Fstar * cosmo_params_global->OMb / cosmo_params_global->OMm;
    double sfr = stellar_mass / (p.sfr_timescale);

    double metallicity = 0.;
    if (astro_options_global->USE_METALLICITY) {
        get_halo_metallicity(sfr, stellar_mass, p.redshift, &metallicity);
    }
    double lx_over_sfr = get_lx_on_sfr(sfr, metallicity, p.lx_over_sfr_norm);

    return sfr * lx_over_sfr;
}

double xray_fraction_doublePL_mcg(double lnM, void *param_struct) {
    struct parameters_gsl_MF_integrals p = *(struct parameters_gsl_MF_integrals *)param_struct;
    double M = exp(lnM);
    double Fstar =
        exp(log_scaling_PL_limit(lnM, p.f_star_norm, p.alpha_star, 7 * M_LN10, p.Mlim_star) -
            p.Mturn_mcg / M - M / p.Mturn_upper + p.f_star_norm);

    double stellar_mass = M * Fstar * cosmo_params_global->OMb / cosmo_params_global->OMm;
    double sfr = stellar_mass / (p.sfr_timescale);

    double metallicity = 0.;
    if (astro_options_global->USE_METALLICITY) {
        get_halo_metallicity(sfr, stellar_mass, p.redshift, &metallicity);
    }
    double lx_over_sfr = get_lx_on_sfr(sfr, metallicity, p.lx_over_sfr_norm);

    return sfr * lx_over_sfr;
}

double conditional_hmf(double growthf, double lnM, double delta, double sigma, int HMF) {
    if (HMF == HMF_PS) {
        return dNdM_conditional_EPS(growthf, lnM, delta, sigma);
    }
    if (HMF == HMF_ST) {
        return dNdM_conditional_ST(growthf, lnM, delta, sigma);
    }
    if (HMF == HMF_DELOS) {
        return dNdlnM_conditional_Delos(growthf, lnM, delta, sigma);
    }
    // NOTE: Normalisation scaling is currently applied outside the integral, per condition
    // This will be the rescaled EPS CMF,
    return dNdM_conditional_EPS(growthf, lnM, delta, sigma);
}

double c_mf_integrand(double lnM, void *param_struct) {
    struct parameters_gsl_MF_integrals params = *(struct parameters_gsl_MF_integrals *)param_struct;
    double growthf = params.growthf;
    double delta = params.delta;  // the condition delta
    double sigma2 = params.sigma_cond;
    int HMF = params.HMF;

    return conditional_hmf(growthf, lnM, delta, sigma2, HMF);
}

double c_fcoll_integrand(double lnM, void *param_struct) {
    return exp(lnM) * c_mf_integrand(lnM, param_struct);
}

double c_nion_integrand_acg(double lnM, void *param_struct) {
    return nion_fraction_acg(lnM, param_struct) * c_mf_integrand(lnM, param_struct);
}

double c_nion_integrand_mcg(double lnM, void *param_struct) {
    return nion_fraction_mcg(lnM, param_struct) * c_mf_integrand(lnM, param_struct);
}

double c_xray_integrand_acg(double lnM, void *param_struct) {
    return xray_fraction_doublePL_acg(lnM, param_struct) * c_mf_integrand(lnM, param_struct);
}

double c_xray_integrand_mcg(double lnM, void *param_struct) {
    return xray_fraction_doublePL_mcg(lnM, param_struct) * c_mf_integrand(lnM, param_struct);
}

double unconditional_hmf(double growthf, double lnM, double z, int HMF) {
    // most of the UMFs are defined with M, but we integrate over lnM
    // NOTE: HMF outside [HMF_PS, HMF_DELOS] gets caught earlier.
    if (HMF == HMF_PS) {
        return dNdlnM_PS(growthf, lnM);
    }
    if (HMF == HMF_ST) {
        return dNdlnM_st(growthf, lnM);
    }
    if (HMF == HMF_WATSON) {
        return dNdlnM_WatsonFOF(growthf, lnM);
    }
    if (HMF == HMF_WATSON_Z) {
        return dNdlnM_WatsonFOF_z(z, growthf, lnM);
    }
    if (HMF == HMF_DELOS) {
        return dNdlnM_Delos(growthf, lnM);
    }
    if (HMF == HMF_REED07) {
        return dNdlnM_Reed07(growthf, lnM);
    }
    if (HMF == HMF_YUNG24) {
        return dNdlnM_Yung24(z, growthf, lnM);
    } else {
        LOG_ERROR("Invalid HMF %d", HMF);
        Throw(ValueError);
    }
}

double u_mf_integrand(double lnM, void *param_struct) {
    struct parameters_gsl_MF_integrals params = *(struct parameters_gsl_MF_integrals *)param_struct;
    double growthf = params.growthf;
    double z = params.redshift;
    int HMF = params.HMF;

    return unconditional_hmf(growthf, lnM, z, HMF);
}

double u_fcoll_integrand(double lnM, void *param_struct) {
    return exp(lnM) * u_mf_integrand(lnM, param_struct);
}

double u_nion_integrand_acg(double lnM, void *param_struct) {
    return nion_fraction_acg(lnM, param_struct) * u_mf_integrand(lnM, param_struct);
}

// The reason this is separated from the above is the second exponent
double u_nion_integrand_mcg(double lnM, void *param_struct) {
    return nion_fraction_mcg(lnM, param_struct) * u_mf_integrand(lnM, param_struct);
}

double u_xray_integrand_acg(double lnM, void *param_struct) {
    return xray_fraction_doublePL_acg(lnM, param_struct) * u_mf_integrand(lnM, param_struct);
}

double u_xray_integrand_mcg(double lnM, void *param_struct) {
    return xray_fraction_doublePL_mcg(lnM, param_struct) * u_mf_integrand(lnM, param_struct);
}

///// INTEGRATION ROUTINES BELOW /////
// Integral of a CMF or UMF
// In future all MF integrals will go through here, simply selecting the integrand function from a
// switch
double IntegratedNdM_QAG(double lnM_lo, double lnM_hi, struct parameters_gsl_MF_integrals params,
                         double (*integrand)(double, void *)) {
    double result, error, lower_limit, upper_limit;
    gsl_function F;
    // double rel_tol = FRACT_FLOAT_ERR*128; //<- relative tolerance
    double rel_tol = 1e-3;  //<- relative tolerance
    int w_size = 1000;
    gsl_integration_workspace *w = gsl_integration_workspace_alloc(w_size);

    int status;
    F.function = integrand;
    F.params = &params;
    lower_limit = lnM_lo;
    upper_limit = lnM_hi;

    gsl_set_error_handler_off();
    status = gsl_integration_qag(&F, lower_limit, upper_limit, 0, rel_tol, w_size,
                                 GSL_INTEG_GAUSS61, w, &result, &error);

    if (status != 0) {
        LOG_ERROR("gsl integration error occured!");
        LOG_ERROR(
            "(function argument): lower_limit=%.3e (%.3e) upper_limit=%.3e (%.3e) rel_tol=%.3e "
            "result=%.3e error=%.3e",
            lower_limit, exp(lower_limit), upper_limit, exp(upper_limit), rel_tol, result, error);
        LOG_ERROR("data: z=%.3e growthf=%.3e  HMF=%d ", params.redshift, params.growthf,
                  params.HMF);
        LOG_ERROR("sigma=%.3e delta=%.3e", params.sigma_cond, params.delta);
        LOG_ERROR("Mturn_acg=%.3e f*=%.3e a*=%.3e Mlim*=%.3e", params.Mturn_acg, params.f_star_norm,
                  params.alpha_star, params.Mlim_star);
        LOG_ERROR("f_escn=%.3e a_esc=%.3e Mlim_esc=%.3e", params.f_esc_norm, params.alpha_esc,
                  params.Mlim_esc);
        LOG_ERROR("sfr_timescale=%.3e lx_over_sfr_norm=%.3e", params.sfr_timescale,
                  params.lx_over_sfr_norm);
        LOG_ERROR("Mturn_mcg %.3e Mturn_up %.3e gamma_type %d", params.Mturn_mcg,
                  params.Mturn_upper, params.gamma_type);
        CATCH_GSL_ERROR(status);
    }

    gsl_integration_workspace_free(w);

    return result;
}

// calculates the weightings and the positions for any Gauss-Legendre quadrature.
// Given the lower and upper limits of integration x1 and x2, and given n, this routine returns
// arrays x[1..n] and w[1..n] of length n, containing the abscissas and weights of the Gauss-
// Legendre n-point quadrature formula.
void gauleg(double x1, double x2, double x[], double w[], int n) {
    int m, j, i;
    double z1, z, xm, xl, pp, p3, p2, p1;

    m = (n + 1) / 2;
    xm = 0.5 * (x2 + x1);
    xl = 0.5 * (x2 - x1);
    for (i = 1; i <= m; i++) {
        // High precision is a good idea for this routine.
        // The roots are symmetric in the interval, so we only have to find half of them.
        // Loop over the desired roots.

        z = cos(3.141592654 * (i - 0.25) / (n + 0.5));

        // Starting with the above approximation to the ith root, we enter the main loop of
        // refinement by Newton’s method.
        do {
            p1 = 1.0;
            p2 = 0.0;
            for (j = 1; j <= n; j++) {
                // Loop up the recurrence relation to get the Legendre polynomial evaluated at z.
                p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            // p1 is now the desired Legendre polynomial. We next compute pp, its derivative, by a
            // standard relation involving also p2, the polynomial of one lower order.
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            z1 = z;
            z = z1 - p1 / pp;
        } while (fabs(z - z1) > EPS2);
        x[i] = xm - xl * z;
        x[n + 1 - i] = xm + xl * z;
        w[i] = 2.0 * xl / ((1.0 - z * z) * pp * pp);
        w[n + 1 - i] = w[i];
    }
}

// Specific initialistion for the global arrays
void initialise_GL(double lnM_Min, double lnM_Max) {
    // don't redo if you don't have to
    if (lnM_Min == GL_limit[0] && lnM_Max == GL_limit[1]) return;

    gauleg(lnM_Min, lnM_Max, xi_GL, wi_GL, NGL_INT);
    GL_limit[0] = lnM_Min;
    GL_limit[1] = lnM_Max;
}

// actually perform the GL integration
// NOTE: that the lnM limits are not used
double IntegratedNdM_GL(double lnM_lo, double lnM_hi, struct parameters_gsl_MF_integrals params,
                        double (*integrand)(double, void *)) {
    int i;
    double integral = 0;
    // compare to lower precision?
    if ((float)lnM_lo != (float)GL_limit[0] || (float)lnM_hi != (float)GL_limit[1]) {
        LOG_ERROR("Integral limits [%.8e %.8e] do not match Gauss Legendre limits [%.8e %.8e]!",
                  exp(lnM_lo), exp(lnM_hi), GL_limit[0], GL_limit[1]);
        Throw(TableGenerationError);
    }

    for (i = 1; i < (NGL_INT + 1); i++) {
        integral += wi_GL[i] * (integrand)(xi_GL[i], &params);
    }

    return integral;
}

#include <gsl/gsl_sf_gamma.h>
// JBM: Integral of a power-law times exponential for EPS: \int dnu nu^beta * exp(-nu/2)/sqrt(nu)
// from numin to infty.
double Fcollapprox(double numin, double beta) {
    // nu is deltacrit^2/sigma^2, corrected by delta(R) and sigma(R)
    double gg = gsl_sf_gamma_inc(0.5 + beta, 0.5 * numin);
    return gg * pow(2, 0.5 + beta) * pow(2.0 * M_PI, -0.5);
}

// This takes into account the last approximation in Munoz+22, where erfc (beta=0) is used
// NOTE: even though nu_condition is defined in the unconditional (no sigma_cond), here it
//   represents where nu_tilde == nu_condition (effectively a final pivot point)
// NOTE: This assumes numin < nucondition, otherise it fails
double Fcollapprox_condition(double numin, double nucondition, double beta) {
    return (Fcollapprox(numin, beta) - Fcollapprox(nucondition, beta)) +
           Fcollapprox(nucondition, 0.) * pow(nucondition, beta);
}

// This routine assumes sharp cutoffs for each turnover rather than exponential, assumes a triple
// power-law form for sigma(M)
//   and takes advantage of the fact that Gamma_inc(x,min) = integral_min^inf (t^(x-1)exp(-t)) dt
//   which is satisfied for the HMF when the above approximations are made
// Originally written by JBM within the GL integration before it was separated here and generalised
// to the other integrals
double MFIntegral_Approx(double lnM_lo, double lnM_hi, struct parameters_gsl_MF_integrals params) {
    // variables used in the calculation
    double delta, sigma_c;
    double index_base;
    if (abs(params.gamma_type) > 4) {
        LOG_ERROR("Approximate Fcoll only works for single power-law scaling relations");
        LOG_ERROR("These include the following General/Conditional integration functions");
        LOG_ERROR("Nhalo, Fcoll, Nion_acg, Nion_mcg");
        LOG_ERROR("Something has gone wrong in the backend such that the 'Gamma-Approx'");
        LOG_ERROR("integration method was used on a more complex scaling relation");
        Throw(TableGenerationError);
    }
    double growthf = params.growthf;
    if (params.gamma_type < 0) {
        // we are a conditional mf
        delta = params.delta;
        sigma_c = params.sigma_cond;
    } else {
        // unconditional
        delta = 0.;
        sigma_c = 0.;
    }

    double lnM_lo_limit = lnM_lo;
    double lnM_hi_limit = lnM_hi;
    //(Speed): by passing in log(M_turnover) i can avoid these 2 log calls
    double lnMturn_l = abs(params.gamma_type < 4) ? log(params.Mturn_acg) : log(params.Mturn_mcg);
    double lnMturn_u = log(params.Mturn_upper);
    //(Speed): LOG(MPIVOTn) can be pre-defined via macro
    double lnMp1 = log(MPIVOT1);
    double lnMp2 = log(MPIVOT2);

    // The below limit setting is done simply so that variables which do not conern particular
    // integrals
    //       can be left undefined, rather than explicitly set to some value (0 or 1e20)
    // Mass and number integrals set the lower cutoff to the integral limit
    if (abs(params.gamma_type) >= 3 && lnMturn_l > lnM_lo_limit) lnM_lo_limit = lnMturn_l;
    // non-minihalo integrals set the upper cutoff to the integral limit
    if (abs(params.gamma_type) == 4 && lnMturn_u < lnM_hi_limit) lnM_hi_limit = lnMturn_u;

    // it is possible for the lower turnover (LW crit or reion feedback)
    //    to be higher than the upper limit (atomic limit) or the condition
    if (lnM_lo_limit >= lnM_hi_limit || evaluate_sigma(lnM_lo_limit) <= sigma_c) {
        return 0.;
    }

    // n_ion or MINI
    if (abs(params.gamma_type) >= 3) index_base = params.alpha_star + params.alpha_esc;
    // fcoll
    else if (abs(params.gamma_type) == 2)
        index_base = 0.;
    // nhalo
    else
        index_base = -1.;

    double delta_arg = pow((physconst.delta_c_sph - delta) / growthf, 2);
    double beta1 = index_base * AINDEX1 * 0.5;  // exponent for Fcollapprox for nu>nupivot1 (large
                                                // M)
    double beta2 =
        index_base * AINDEX2 * 0.5;  // exponent for Fcollapprox for nupivot2<nu<nupivot1 (small M)
    double beta3 =
        index_base * AINDEX3 * 0.5;  // exponent for Fcollapprox for nu<nupivot2 (smallest M)

    // There are 5 nu(M) points of interest: the two power-law pivot points, the lower and upper
    // integral limits and the condition.
    // NOTE: Since sigma(M) is approximated as a power law, not (sigma(M)^2 - sigma_cond^2), this is
    // not a simple gamma function.
    //  note especially which nu subtracts the condition sigma and not, see Appendix B of Munoz+22
    //  (2110.13919)
    double sigma_pivot1 = evaluate_sigma(lnMp1);
    double sigma_pivot2 = evaluate_sigma(lnMp2);
    double sigma_lo_limit = evaluate_sigma(lnM_lo_limit);
    double sigma_hi_limit = evaluate_sigma(lnM_hi_limit);

    // These nu use the CMF delta (subtracted the condition delta), but not the condition sigma
    double nu_pivot1_umf = delta_arg / (sigma_pivot1 * sigma_pivot1);
    double nu_pivot2_umf = delta_arg / (sigma_pivot2 * sigma_pivot2);
    double nu_condition = delta_arg / (sigma_c * sigma_c);

    double nu_pivot1 = delta_arg / (sigma_pivot1 * sigma_pivot1 - sigma_c * sigma_c);
    double nu_pivot2 = delta_arg / (sigma_pivot2 * sigma_pivot2 - sigma_c * sigma_c);

    // These nu subtract the condition sigma as in the CMF
    double nu_lo_limit = delta_arg / (sigma_lo_limit * sigma_lo_limit - sigma_c * sigma_c);
    double nu_hi_limit = delta_arg / (sigma_hi_limit * sigma_hi_limit - sigma_c * sigma_c);

    double fcoll = 0.;

    // NOTES: For speed the minihalos ignore the condition mass limit (assuming nu_hi_limit(tilde) <
    // nu_condition (no tilde))
    //     and never get into the high mass power law (nu_hi_limit < nu_pivot1 (both tilde))
    // ACGs ignore the upper mass limit (no upper turnover), both assume the condition is above the
    // highest pivot
    if (abs(params.gamma_type) == 4) {
        // re-written for further speedups
        if (nu_hi_limit <= nu_pivot2) {  // if both are below pivot2 don't bother adding and
                                         // subtracting the high contribution
            fcoll += (Fcollapprox(nu_lo_limit, beta3)) * pow(nu_pivot2_umf, -beta3);
            fcoll -= (Fcollapprox(nu_hi_limit, beta3)) * pow(nu_pivot2_umf, -beta3);
        } else {
            fcoll -= (Fcollapprox(nu_hi_limit, beta2)) * pow(nu_pivot1_umf, -beta2);
            if (nu_lo_limit > nu_pivot2) {
                fcoll += (Fcollapprox(nu_lo_limit, beta2)) * pow(nu_pivot1_umf, -beta2);
            } else {
                fcoll += (Fcollapprox(nu_pivot2, beta2)) * pow(nu_pivot1_umf, -beta2);
                fcoll += (Fcollapprox(nu_lo_limit, beta3) - Fcollapprox(nu_pivot2, beta3)) *
                         pow(nu_pivot2_umf, -beta3);
            }
        }
    } else {
        if (nu_lo_limit >=
            nu_condition) {  // fully in the flat part of sigma(nu), M^alpha is nu-independent.
            // This is just an erfc, remembering that the conditional nu can be higher than the
            // unconditional nu of the condition
            return Fcollapprox(nu_lo_limit, 0.);
        }

        if (nu_lo_limit >= nu_pivot1) {
            // We use the condition version wherever the nu range may intersect nu_condition (i.e
            // beta1)
            fcoll += Fcollapprox_condition(nu_lo_limit, nu_condition, beta1) *
                     pow(nu_pivot1_umf, -beta1);
        } else {
            fcoll +=
                Fcollapprox_condition(nu_pivot1, nu_condition, beta1) * pow(nu_pivot1_umf, -beta1);
            if (nu_lo_limit > nu_pivot2) {
                fcoll += (Fcollapprox(nu_lo_limit, beta2) - Fcollapprox(nu_pivot1, beta2)) *
                         pow(nu_pivot1_umf, -beta2);
            } else {
                fcoll += (Fcollapprox(nu_pivot2, beta2) - Fcollapprox(nu_pivot1, beta2)) *
                         pow(nu_pivot1_umf, -beta2);
                fcoll += (Fcollapprox(nu_lo_limit, beta3) - Fcollapprox(nu_pivot2, beta3)) *
                         pow(nu_pivot2_umf, -beta3);
            }
        }
    }

    if (fcoll <= 0.0) {
        LOG_DEBUG("Negative fcoll? fc=%.1le\n", fcoll);
        fcoll = 1e-40;
    }
    return fcoll;
}

double IntegratedNdM(double lnM_lo, double lnM_hi, struct parameters_gsl_MF_integrals params,
                     double (*integrand)(double, void *), int method) {
    if (method == 0 || (method == 1 && params.delta > CRIT_DENS_TRANSITION))
        return IntegratedNdM_QAG(lnM_lo, lnM_hi, params, integrand);
    if (method == 1) return IntegratedNdM_GL(lnM_lo, lnM_hi, params, integrand);
    if (method == 2) return MFIntegral_Approx(lnM_lo, lnM_hi, params);

    LOG_ERROR("Invalid integration method %d", method);
    Throw(ValueError);
}

// Some wrappers over the integration functions for specific integrals//

/*
 FUNCTION fcoll_unconditional_eps(z, M)
 Computes the fraction of mass contained in haloes with mass > M at redshift z
 */
double fcoll_unconditional_eps(double z, double M) {
    double del, sig;

    del = physconst.delta_c_sph / dicke(z);  // regular spherical collapse delta
    sig = sigma_z0(M);

    return splined_erfc(del / (sqrt(2) * sig));
}

/*
 FUNCTION FgtrM_wsigma(z, sigma_z0(M))
 Computes the fraction of mass contained in haloes with mass > M at redshift z.
 Requires sigma_z0(M) rather than M to make certain heating integrals faster
 */
double FgtrM_wsigma(double z, double sig) {
    double del;

    del = physconst.delta_c_sph / dicke(z);  // regular spherical collapse delta

    return splined_erfc(del / (sqrt(2) * sig));
}

double nhalo_unconditional(double z, double lnM_min, double lnM_max) {
    struct parameters_gsl_MF_integrals integral_params = {
        .redshift = z,
        .growthf = dicke(z),
        .HMF = matter_options_global->HMF,
        .gamma_type = 1,
    };
    double nhalo_integral = IntegratedNdM(lnM_min, lnM_max, integral_params, &u_mf_integrand, 0);
    return nhalo_integral * RHOcrit * cosmo_params_global->OMm;
}

double fcoll_unconditional(double z, double lnM_min, double lnM_max) {
    struct parameters_gsl_MF_integrals integral_params = {
        .redshift = z,
        .growthf = dicke(z),
        .HMF = matter_options_global->HMF,
        .gamma_type = 2,
    };
    return IntegratedNdM(lnM_min, lnM_max, integral_params, &u_fcoll_integrand, 0);
}

double nion_unconditional_acg_integral(double z, double lnM_Min, double lnM_Max, double mturn_acg,
                                       ScalingConstants *sc) {
    struct parameters_gsl_MF_integrals params = {
        .redshift = z,
        .growthf = dicke(z),
        .Mturn_acg = mturn_acg,
        .alpha_star = sc->alpha_star_acg,
        .alpha_esc = sc->alpha_esc,
        .f_star_norm = log(sc->fstar_10_acg),
        .f_esc_norm = log(sc->fesc_10_acg),
        .Mlim_star = log(sc->Mlim_Fstar_acg),
        .Mlim_esc = log(sc->Mlim_Fesc_acg),
        .HMF = matter_options_global->HMF,
        .gamma_type = 3,
    };
    return IntegratedNdM(lnM_Min, lnM_Max, params, &u_nion_integrand_acg, 0);
}

double nion_unconditional_mcg_integral(double z, double lnM_Min, double lnM_Max, double mturn_acg,
                                       double mturn_mcg, ScalingConstants *sc) {
    struct parameters_gsl_MF_integrals params = {
        .redshift = z,
        .growthf = dicke(z),
        .Mturn_mcg = mturn_mcg,
        .Mturn_upper = sc->atomic_cooling_threshold,
        .alpha_star = sc->alpha_star_mcg,
        .alpha_esc = sc->alpha_esc,
        .f_star_norm = log(sc->fstar_7_mcg),
        .f_esc_norm = log(sc->fesc_7_mcg),
        .Mlim_star = log(sc->Mlim_Fstar_mcg),
        .Mlim_esc = log(sc->Mlim_Fesc_mcg),
        .HMF = matter_options_global->HMF,
        .gamma_type = 4,
    };
    return IntegratedNdM(lnM_Min, lnM_Max, params, &u_nion_integrand_mcg, 0);
}

double xray_emissivity_unconditional_acg(double z, double lnM_Min, double lnM_Max, double mturn_acg,
                                         ScalingConstants *sc) {
    struct parameters_gsl_MF_integrals params = {
        .redshift = z,
        .growthf = dicke(z),
        .Mturn_acg = mturn_acg,
        .alpha_star = sc->alpha_star_acg,
        .f_star_norm = log(sc->fstar_10_acg),
        .Mlim_star = log(sc->Mlim_Fstar_acg),
        .HMF = matter_options_global->HMF,
        .lx_over_sfr_norm = sc->lx_over_sfr_acg,
        .sfr_timescale = sc->sfr_timescale,
        .gamma_type = 5,
    };
    double xray_integral = IntegratedNdM(lnM_Min, lnM_Max, params, &u_xray_integrand_acg, 0);
    return xray_integral * RHOcrit * cosmo_params_global->OMm;
}

double xray_emissivity_unconditional_mcg(double z, double lnM_Min, double lnM_Max, double mturn_acg,
                                         double mturn_mcg, ScalingConstants *sc) {
    // MCGs cannot form if the ACG turnover mass is above the atomic cooling threshold
    // (the multiplication by 1.001 is to avoid floating point issues)
    if (mturn_acg > sc->atomic_cooling_threshold * 1.001) {
        return 0.;
    }

    struct parameters_gsl_MF_integrals params = {
        .redshift = z,
        .growthf = dicke(z),
        .Mturn_acg = mturn_acg,
        .Mturn_mcg = mturn_mcg,
        .Mturn_upper = sc->atomic_cooling_threshold,
        .alpha_star = sc->alpha_star_mcg,
        .f_star_norm = log(sc->fstar_7_mcg),
        .Mlim_star = log(sc->Mlim_Fstar_mcg),
        .HMF = matter_options_global->HMF,
        .lx_over_sfr_norm = sc->lx_over_sfr_mcg,
        .sfr_timescale = sc->sfr_timescale,
        .gamma_type = 6,
    };
    double xray_integral = IntegratedNdM(lnM_Min, lnM_Max, params, &u_xray_integrand_mcg, 0);
    return xray_integral * RHOcrit * cosmo_params_global->OMm;
}

double nhalo_conditional(double growthf, double lnM1, double lnM2, double lnM_cond, double sigma,
                         double delta, int method) {
    struct parameters_gsl_MF_integrals params = {
        .growthf = growthf,
        .HMF = matter_options_global->HMF,
        .sigma_cond = sigma,
        .delta = delta,
        .gamma_type = -1,
    };

    // NOTE: The delta <=-1 limit has been removed in all hmf integrals as it created a
    // discontinuity
    if (lnM1 >= lnM_cond) return 0.;
    // return 1 halo AT THE CONDITION MASS if delta is exceeded
    if (delta > MAX_DELTAC_FRAC * get_delta_crit(params.HMF, sigma, growthf)) {
        // this limit is not ideal, but covers floating point errors when we set lnM2==log(M_cond)
        if (lnM_cond * (1 - FRACT_FLOAT_ERR) <= lnM2)
            return RHOcrit * cosmo_params_global->OMm / exp(lnM_cond);
        else
            return 0.;
    }

    double nhalo_integral = IntegratedNdM(lnM1, lnM2, params, &c_mf_integrand, method);
    return nhalo_integral * RHOcrit * cosmo_params_global->OMm;
}

double fcoll_conditional(double growthf, double lnM1, double lnM2, double lnM_cond, double sigma,
                         double delta, int method) {
    struct parameters_gsl_MF_integrals params = {
        .growthf = growthf,
        .HMF = matter_options_global->HMF,
        .sigma_cond = sigma,
        .delta = delta,
        .gamma_type = -2,
    };

    if (lnM1 >= lnM_cond) return 0.;
    // return 100% of mass AT THE CONDITION MASS if delta is exceeded
    if (delta > MAX_DELTAC_FRAC * get_delta_crit(params.HMF, sigma, growthf)) {
        // this limit is not ideal, but covers floating point errors when we set lnM2==log(M_cond)
        if (lnM_cond * (1 - FRACT_FLOAT_ERR) <= lnM2)
            return 1.;
        else
            return 0.;
    }
    return IntegratedNdM(lnM1, lnM2, params, &c_fcoll_integrand, method);
}

double nion_conditional_mcg_integral(double growthf, double lnM1, double lnM2, double lnM_cond,
                                     double sigma2, double delta2, double mturn_acg,
                                     double mturn_mcg, ScalingConstants *sc, int method) {
    struct parameters_gsl_MF_integrals params = {
        .growthf = growthf,
        .Mturn_mcg = mturn_mcg,
        .Mturn_upper = sc->atomic_cooling_threshold,
        .alpha_star = sc->alpha_star_mcg,
        .alpha_esc = sc->alpha_esc,
        .f_star_norm = log(sc->fstar_7_mcg),
        .f_esc_norm = log(sc->fesc_7_mcg),
        .Mlim_star = log(sc->Mlim_Fstar_mcg),
        .Mlim_esc = log(sc->Mlim_Fesc_mcg),
        .HMF = matter_options_global->HMF,
        .sigma_cond = sigma2,
        .delta = delta2,
        .gamma_type = -4,
    };

    if (lnM1 >= lnM_cond) return 0.;
    // return 1 halo at the condition mass if delta is exceeded
    // NOTE: this will almost always be zero, due to the upper turover,
    //  however this replaces an integral so it won't be slow
    if (delta2 > MAX_DELTAC_FRAC * get_delta_crit(params.HMF, sigma2, growthf)) {
        // this limit is not ideal, but covers floating point errors when we set lnM2==log(M_cond)
        // NOTE: condition mass is used as if it were Lagrangian (no 1+delta)
        if (lnM_cond * (1 - FRACT_FLOAT_ERR) <= lnM2)
            return nion_fraction_mcg(lnM_cond, &params) / exp(lnM_cond);
        else
            return 0.;
    }

    // If we don't have a corresponding CMF, use EPS and normalise
    // NOTE: it's possible we may want to use another default
    if (params.HMF != HMF_PS && params.HMF != HMF_ST && params.HMF != HMF_DELOS)
        params.HMF = HMF_PS;

    return IntegratedNdM(lnM1, lnM2, params, &c_nion_integrand_mcg, method);
}

double nion_conditional_acg_integral(double growthf, double lnM1, double lnM2, double lnM_cond,
                                     double sigma2, double delta2, double mturn_acg,
                                     ScalingConstants *sc, int method) {
    struct parameters_gsl_MF_integrals params = {
        .growthf = growthf,
        .Mturn_acg = mturn_acg,
        .alpha_star = sc->alpha_star_acg,
        .alpha_esc = sc->alpha_esc,
        .f_star_norm = log(sc->fstar_10_acg),
        .f_esc_norm = log(sc->fesc_10_acg),
        .Mlim_star = log(sc->Mlim_Fstar_acg),
        .Mlim_esc = log(sc->Mlim_Fesc_acg),
        .HMF = matter_options_global->HMF,
        .sigma_cond = sigma2,
        .delta = delta2,
        .gamma_type = -3,
    };

    if (lnM1 >= lnM_cond) return 0.;
    // return 1 halo at the condition mass if delta is exceeded and the condition is within the
    // integral limits
    if (delta2 > MAX_DELTAC_FRAC * get_delta_crit(params.HMF, sigma2, growthf)) {
        // this limit is not ideal, but covers floating point errors when we set lnM2==log(M_cond)
        // NOTE: condition mass is used as if it were Lagrangian (no 1+delta)
        if (lnM_cond * (1 - FRACT_FLOAT_ERR) <= lnM2)
            return nion_fraction_acg(lnM_cond, &params) / exp(lnM_cond);

        return 0.;
    }

    // If we don't have a corresponding CMF, use EPS and normalise
    // NOTE: it's possible we may want to use another default
    if (params.HMF != HMF_PS && params.HMF != HMF_ST && params.HMF != HMF_DELOS)
        params.HMF = HMF_PS;
    return IntegratedNdM(lnM1, lnM2, params, &c_nion_integrand_acg, method);
}

double xray_emissivity_conditional_acg(double redshift, double growthf, double lnM1, double lnM2,
                                       double lnM_cond, double sigma2, double delta2,
                                       double mturn_acg, ScalingConstants *sc, int method) {
    struct parameters_gsl_MF_integrals params = {
        .redshift = redshift,
        .growthf = growthf,
        .Mturn_acg = mturn_acg,
        .alpha_star = sc->alpha_star_acg,
        .f_star_norm = log(sc->fstar_10_acg),
        .Mlim_star = log(sc->Mlim_Fstar_acg),
        .HMF = matter_options_global->HMF,
        .lx_over_sfr_norm = sc->lx_over_sfr_acg,
        .sfr_timescale = sc->sfr_timescale,
        .sigma_cond = sigma2,
        .delta = delta2,
        .gamma_type = -5,
    };

    if (lnM1 >= lnM_cond) return 0.;
    // return 1 halo at the condition mass if delta is exceeded
    if (delta2 > MAX_DELTAC_FRAC * get_delta_crit(params.HMF, sigma2, growthf)) {
        // this limit is not ideal, but covers floating point errors when we set lnM2==log(M_cond)
        // NOTE: condition mass is used as if it were Lagrangian (no 1+delta)
        if (lnM_cond * (1 - FRACT_FLOAT_ERR) <= lnM2)
            return xray_fraction_doublePL_acg(lnM_cond, &params) / exp(lnM_cond) * RHOcrit *
                   cosmo_params_global->OMm;
        else
            return 0.;
    }

    // If we don't have a corresponding CMF, use EPS and normalise
    // NOTE: it's possible we may want to use another default
    if (params.HMF != HMF_PS && params.HMF != HMF_ST && params.HMF != HMF_DELOS)
        params.HMF = HMF_PS;

    double xray_integral = IntegratedNdM(lnM1, lnM2, params, &c_xray_integrand_acg, method);
    return xray_integral * RHOcrit * cosmo_params_global->OMm;
}

double xray_emissivity_conditional_mcg(double redshift, double growthf, double lnM1, double lnM2,
                                       double lnM_cond, double sigma2, double delta2,
                                       double mturn_acg, double mturn_mcg, ScalingConstants *sc,
                                       int method) {
    // MCGs cannot form if the ACG turnover mass is above the atomic cooling threshold
    // (the multiplication by 1.001 is to avoid floating point issues)
    if (mturn_acg > sc->atomic_cooling_threshold * 1.001) {
        return 0.;
    }

    struct parameters_gsl_MF_integrals params = {
        .redshift = redshift,
        .growthf = growthf,
        .Mturn_acg = mturn_acg,
        .Mturn_mcg = mturn_mcg,
        .Mturn_upper = sc->atomic_cooling_threshold,
        .alpha_star = sc->alpha_star_mcg,
        .f_star_norm = log(sc->fstar_7_mcg),
        .Mlim_star = log(sc->Mlim_Fstar_mcg),
        .HMF = matter_options_global->HMF,
        .lx_over_sfr_norm = sc->lx_over_sfr_mcg,
        .sfr_timescale = sc->sfr_timescale,
        .sigma_cond = sigma2,
        .delta = delta2,
        .gamma_type = -6,
    };

    if (lnM1 >= lnM_cond) return 0.;
    // return 1 halo at the condition mass if delta is exceeded
    if (delta2 > MAX_DELTAC_FRAC * get_delta_crit(params.HMF, sigma2, growthf)) {
        // this limit is not ideal, but covers floating point errors when we set lnM2==log(M_cond)
        // NOTE: condition mass is used as if it were Lagrangian (no 1+delta)
        if (lnM_cond * (1 - FRACT_FLOAT_ERR) <= lnM2)
            return xray_fraction_doublePL_mcg(lnM_cond, &params) / exp(lnM_cond) * RHOcrit *
                   cosmo_params_global->OMm;
        else
            return 0.;
    }

    // If we don't have a corresponding CMF, use EPS and normalise
    // NOTE: it's possible we may want to use another default
    if (params.HMF != HMF_PS && params.HMF != HMF_ST && params.HMF != HMF_DELOS)
        params.HMF = HMF_PS;

    double xray_integral = IntegratedNdM(lnM1, lnM2, params, &c_xray_integrand_mcg, method);
    return xray_integral * RHOcrit * cosmo_params_global->OMm;
}

double sfrd_unconditional_acg(double z, double lnM_Min, double lnM_Max, double mturn_acg,
                              ScalingConstants *sc) {
    double sfrd_integral;
    if (source_model_is_mass_dependent(matter_options_global->SOURCE_MODEL)) {
        // NOTE: We use the same Nion integral to compute the SFRD integral, but we eliminate the
        // escape fraction terms
        ScalingConstants sc_sfrd;
        sc_sfrd = evolve_scaling_constants_sfr(sc);
        sfrd_integral = nion_unconditional_acg_integral(z, lnM_Min, lnM_Max, mturn_acg, &sc_sfrd);
    } else {
        sfrd_integral = dfcoll_dz_unconditional(z, lnM_Min, lnM_Max);
    }
    return sfrd_integral * RHOcrit * cosmo_params_global->OMb * sc->fstar_10_acg /
           sc->sfr_timescale;
}

double sfrd_unconditional_mcg(double z, double lnM_Min, double lnM_Max, double mturn_acg,
                              double mturn_mcg, ScalingConstants *sc) {
    // MCGs cannot form if the ACG turnover mass is above the atomic cooling threshold
    // (the multiplication by 1.001 is to avoid floating point issues)
    if (mturn_acg > sc->atomic_cooling_threshold * 1.001) {
        return 0.;
    }

    // NOTE: We use the same Nion integral to compute the SFRD integral, but we eliminate the escape
    // fraction terms
    ScalingConstants sc_sfrd;
    sc_sfrd = evolve_scaling_constants_sfr(sc);
    double sfrd_integral =
        nion_unconditional_mcg_integral(z, lnM_Min, lnM_Max, mturn_acg, mturn_mcg, &sc_sfrd);
    return sfrd_integral * RHOcrit * cosmo_params_global->OMb * sc->fstar_7_mcg / sc->sfr_timescale;
}

double nion_unconditional_acg(double z, double lnM_Min, double lnM_Max, double mturn_acg,
                              ScalingConstants *sc) {
    double nion_integral, nion_prefactor;
    if (source_model_is_mass_dependent(matter_options_global->SOURCE_MODEL)) {
        nion_integral = nion_unconditional_acg_integral(z, lnM_Min, lnM_Max, mturn_acg, sc);
        nion_prefactor = sc->fstar_10_acg * sc->fesc_10_acg * sc->pop2_ion;
    } else {
        nion_integral = fcoll_unconditional(z, lnM_Min, lnM_Max);
        nion_prefactor = astro_params_global->HII_EFF_FACTOR;
    }
    return nion_integral * nion_prefactor;
}

double nion_unconditional_mcg(double z, double lnM_Min, double lnM_Max, double mturn_acg,
                              double mturn_mcg, ScalingConstants *sc) {
    // MCGs cannot form if the ACG turnover mass is above the atomic cooling threshold
    // (the multiplication by 1.001 is to avoid floating point issues)
    if (mturn_acg > sc->atomic_cooling_threshold * 1.001) {
        return 0.;
    }

    double nion_integral, nion_prefactor;
    nion_integral = nion_unconditional_mcg_integral(z, lnM_Min, lnM_Max, mturn_acg, mturn_mcg, sc);
    nion_prefactor = sc->fstar_7_mcg * sc->fesc_7_mcg * sc->pop3_ion;
    return nion_integral * nion_prefactor;
}

double sfrd_conditional_acg(double growthf, double lnM1, double lnM2, double lnM_cond,
                            double sigma2, double delta2, double mturn_acg, ScalingConstants *sc,
                            int method) {
    double sfrd_integral;
    if (source_model_is_mass_dependent(matter_options_global->SOURCE_MODEL)) {
        // NOTE: We use the same Nion integral to compute the SFRD integral, but we eliminate the
        // escape fraction terms
        ScalingConstants sc_sfrd;
        sc_sfrd = evolve_scaling_constants_sfr(sc);
        sfrd_integral = nion_conditional_acg_integral(growthf, lnM1, lnM2, lnM_cond, sigma2, delta2,
                                                      mturn_acg, &sc_sfrd, method);
    } else {
        sfrd_integral = dfcoll_dz_conditional_eps(sc->redshift, sc->sigma_min_sfr, delta2, sigma2);
    }
    return sfrd_integral * RHOcrit * cosmo_params_global->OMb * sc->fstar_10_acg /
           sc->sfr_timescale;
}

double sfrd_conditional_mcg(double growthf, double lnM1, double lnM2, double lnM_cond,
                            double sigma2, double delta2, double mturn_acg, double mturn_mcg,
                            ScalingConstants *sc, int method) {
    // MCGs cannot form if the ACG turnover mass is above the atomic cooling threshold
    // (the multiplication by 1.001 is to avoid floating point issues)
    if (mturn_acg > sc->atomic_cooling_threshold * 1.001) {
        return 0.;
    }

    // NOTE: We use the same Nion integral to compute the SFRD integral, but we eliminate the escape
    // fraction terms
    ScalingConstants sc_sfrd;
    sc_sfrd = evolve_scaling_constants_sfr(sc);

    double sfrd_integral = nion_conditional_mcg_integral(
        growthf, lnM1, lnM2, lnM_cond, sigma2, delta2, mturn_acg, mturn_mcg, &sc_sfrd, method);
    return sfrd_integral * RHOcrit * cosmo_params_global->OMb * sc->fstar_7_mcg / sc->sfr_timescale;
}

double nion_conditional_acg(double growthf, double lnM1, double lnM2, double lnM_cond,
                            double sigma2, double delta2, double mturn_acg, ScalingConstants *sc,
                            int method) {
    double nion_integral, nion_prefactor;
    if (source_model_is_mass_dependent(matter_options_global->SOURCE_MODEL)) {
        nion_integral = nion_conditional_acg_integral(growthf, lnM1, lnM2, lnM_cond, sigma2, delta2,
                                                      mturn_acg, sc, method);
        nion_prefactor = sc->fstar_10_acg * sc->fesc_10_acg * sc->pop2_ion;
    } else {
        nion_integral = fcoll_conditional_eps(growthf, delta2, sc->sigma_min_ion, sigma2);
        nion_prefactor = astro_params_global->HII_EFF_FACTOR;
    }
    return nion_integral * nion_prefactor;
}

double nion_conditional_mcg(double growthf, double lnM1, double lnM2, double lnM_cond,
                            double sigma2, double delta2, double mturn_acg, double mturn_mcg,
                            ScalingConstants *sc, int method) {
    // MCGs cannot form if the ACG turnover mass is above the atomic cooling threshold
    // (the multiplication by 1.001 is to avoid floating point issues)
    if (mturn_acg > sc->atomic_cooling_threshold * 1.001) {
        return 0.;
    }

    double nion_integral, nion_prefactor;
    nion_integral = nion_conditional_mcg_integral(growthf, lnM1, lnM2, lnM_cond, sigma2, delta2,
                                                  mturn_acg, mturn_mcg, sc, method);
    nion_prefactor = sc->fstar_7_mcg * sc->fesc_7_mcg * sc->pop3_ion;
    return nion_integral * nion_prefactor;
}

float erfcc(float x) {
    double t, q, ans;

    q = fabs(x);
    t = 1.0 / (1.0 + 0.5 * q);
    ans =
        t *
        exp(-q * q - 1.2655122 +
            t * (1.0000237 +
                 t * (0.374092 +
                      t * (0.0967842 +
                           t * (-0.1862881 +
                                t * (0.2788681 + t * (-1.13520398 +
                                                      t * (1.4885159 + t * (-0.82215223 +
                                                                            t * 0.17087277)))))))));
    return x >= 0.0 ? ans : 2.0 - ans;
}

double splined_erfc(double x) {
    if (x < 0) {
        return 1.0;
    }

    // The Actual ERFC spline was removed a while ago, if we remake it it should be
    //   in interp_tables.c with the others as an RGTable1D
    return erfcc(x);
}

/*
 calculates the fraction of mass contained in haloes with mass > M at redshift z,
 in regions with a linear overdensity of del_bias, and standard deviation sig_bias
*/

// I wrote a version of FgtrM which takes the growth func instead of z for a bit of speed
double fcoll_conditional_eps(float growthf, float del_bias, float sig_small, float sig_large) {
    double del, sig;
    if (sig_large > sig_small) {  // biased region is smaller that halo!
        LOG_ERROR("Trying to compute FgtrM in region where M_min > M_max");
        Throw(ValueError);
    }
    // sometimes they are the same to float precision, where the M_condition ~ M_Min
    if (sig_large == sig_small) {
        return 0.;
    }
    // del = physconst.delta_c_sph/growthf - del_bias; //NOTE HERE DELTA EXTRAPOLATED TO z=0
    sig = sqrt(sig_small * sig_small - sig_large * sig_large);
    del = (physconst.delta_c_sph - del_bias) / growthf;

    // if the density is above critical on this scale, it is collapsed
    // NOTE: should we allow del < 0??? We would need to change dfcolldz to prevent zero dfcoll
    //  if(del < FRACT_FLOAT_ERR){
    //      return 1.;
    //  }
    return splined_erfc(del / (sqrt(2) * sig));
}

/* Uses sigma parameters instead of Mass for scale */
double sigmaparam_FgtrM_bias(float z, float sigsmallR, float del_bias, float sig_bias) {
    return fcoll_conditional_eps(dicke(z), del_bias, sigsmallR, sig_bias);
}

double FgtrM_bias(double z, double M, double del_bias, double sig_bias) {
    return sigmaparam_FgtrM_bias(z, evaluate_sigma(log(M)), del_bias, sig_bias);
}

//  Redshift derivative of the conditional collapsed fraction (assuming EPS)
float dfcoll_dz_conditional_eps(float z, float sigma_min, float del_bias, float sig_bias) {
    double dz, z1, z2;
    double fc1, fc2, ans;

    dz = 0.001;
    z1 = z + dz;
    z2 = z - dz;
    fc1 = sigmaparam_FgtrM_bias(z1, sigma_min, del_bias, sig_bias);
    fc2 = sigmaparam_FgtrM_bias(z2, sigma_min, del_bias, sig_bias);
    ans = (fc1 - fc2) / (2.0 * dz);
    return ans;
}

//  Redshift derivative of the unconditional collapsed fraction (for any HMF)
double dfcoll_dz_unconditional(float z, double lnMmin, double lnMmax) {
    double dz, z1, z2;
    double fc1, fc2, ans;
    dz = 0.001;
    z1 = z + dz;
    z2 = z - dz;
    fc1 = fcoll_unconditional(z1, lnMmin, lnMmax);
    fc2 = fcoll_unconditional(z2, lnMmin, lnMmax);
    ans = (fc1 - fc2) / (2.0 * dz);
    return ans;
}
/* compute a mass limit where the stellar baryon fraction and the escape fraction exceed unity */
// NOTE (JD): Why aren't we using 1e10 * pow(FRAC,-1/PL)? what am I missing here that makes the
// rootfind necessary
float Mass_limit(float logM, float PL, float FRAC) { return FRAC * pow(pow(10., logM) / 1e10, PL); }
void bisection(float *x, float xlow, float xup, int *iter) {
    *x = (xlow + xup) / 2.;
    ++(*iter);
}

float Mass_limit_bisection(float Mmin, float Mmax, float PL, float FRAC) {
    int iter, max_iter = 200;
    float rel_tol = 0.001;
    float logMlow, logMupper, x, x1;
    iter = 0;
    logMlow = log10(Mmin);
    logMupper = log10(Mmax);

    if (PL < 0.) {
        if (Mass_limit(logMlow, PL, FRAC) <= 1.) {
            return Mmin;
        }
    } else if (PL > 0.) {
        if (Mass_limit(logMupper, PL, FRAC) <= 1.) {
            return Mmax;
        }
    } else
        return 0;
    bisection(&x, logMlow, logMupper, &iter);
    do {
        if ((Mass_limit(logMlow, PL, FRAC) - 1.) * (Mass_limit(x, PL, FRAC) - 1.) < 0.)
            logMupper = x;
        else
            logMlow = x;
        bisection(&x1, logMlow, logMupper, &iter);
        if (fabs(x1 - x) < rel_tol) {
            return pow(10., x1);
        }
        x = x1;
    } while (iter < max_iter);

    // Got to max_iter without finding a solution.
    LOG_ERROR(
        "Failed to find a mass limit to regulate stellar fraction/escape fraction is between 0 and "
        "1.");
    LOG_ERROR(" The solution does not converge or iterations are not sufficient.");
    //    Throw(ParameterError);
    Throw(MassDepZetaError);

    return (0.0);
}
// set the minimum source mass for the integrals, If we have an exponential cutoff we go below the
// chosen mass by a factor of 50 NOTE: previously, with USE_MCGS, the sigma table was
// initialised with M_MIN_INTEGRAL/50, but then all integrals perofmed
//       from M_MIN_INTEGRAL
double minimum_source_mass(double redshift, bool xray) {
    double Mmin, min_factor, mu_factor, t_vir_min;
    if (source_model_is_mass_dependent(matter_options_global->SOURCE_MODEL) &&
        !astro_options_global->USE_MCGS)
        min_factor = 50.;  // small lower bound to cover far below the turnover
    else
        min_factor = 1.;  // sharp cutoff

    if (astro_options_global->USE_MCGS) {
        Mmin = M_MIN_INTEGRAL;  // overrides the rest of the options
    } else if (astro_options_global->M_MIN_in_Mass) {
        // NOTE: previously this divided Mturn by 50 in spin temperature, but not in the ionised box
        //      which I think is a bug with M_MIN_in_Mass, since there is a sharp cutoff
        Mmin = astro_params_global->M_TURN_STELLAR_FEEDBACK;
    } else {
        // if the virial temp minimum is set below ionisation we need to set mu accordingly
        t_vir_min = xray ? astro_params_global->X_RAY_Tvir_MIN : astro_params_global->ION_Tvir_MIN;
        mu_factor = t_vir_min < 9.99999e3 ? 1.22 : 0.6;
        Mmin = TtoM(redshift, t_vir_min, mu_factor);
    }

    // Unused WDM model
    //  if(P_CUTOFF){
    //      Mmin = fmax(Mmin,M_J_WDM());
    //  }

    Mmin /= min_factor;

    return Mmin;
}
