#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <cstring>
#include <stdexcept>
#include <string>

namespace nb = nanobind;

extern "C" {
#include "21cmFAST.h"
}

// Copy a Python string into one of ConfigSettings' fixed-size path buffers,
// refusing strings that would not fit rather than overrunning the buffer.
template <size_t N>
static void copy_path(char (&dest)[N], const std::string& path, const char* name) {
    if (path.size() >= N) {
        throw std::length_error(std::string(name) + " is longer than " + std::to_string(N - 1) +
                                " characters: " + path);
    }
    std::memcpy(dest, path.c_str(), path.size() + 1);
}

NB_MODULE(c_21cmfast, m) {
    m.doc() = "This is the docstring for the 21cmFAST Python extension.";

    // Bind input parameters

    // Bind CosmoParams
    nb::class_<CosmoParams>(m, "CosmoParams")
        .def(nb::init<>())
        .def_rw("hlittle", &CosmoParams::hlittle)
        .def_rw("OMm", &CosmoParams::OMm)
        .def_rw("OMl", &CosmoParams::OMl)
        .def_rw("OMb", &CosmoParams::OMb)
        .def_rw("POWER_INDEX", &CosmoParams::POWER_INDEX)
        .def_rw("OMn", &CosmoParams::OMn)
        .def_rw("OMk", &CosmoParams::OMk)
        .def_rw("OMr", &CosmoParams::OMr)
        .def_rw("OMtot", &CosmoParams::OMtot)
        .def_rw("Y_He", &CosmoParams::Y_He)
        .def_rw("wl", &CosmoParams::wl);

    // Bind SimulationOptions
    nb::class_<SimulationOptions>(m, "SimulationOptions")
        .def(nb::init<>())
        .def_rw("HII_DIM", &SimulationOptions::HII_DIM)
        .def_rw("DIM", &SimulationOptions::DIM)
        .def_rw("BOX_LEN", &SimulationOptions::BOX_LEN)
        .def_rw("NON_CUBIC_FACTOR", &SimulationOptions::NON_CUBIC_FACTOR)
        .def_rw("N_THREADS", &SimulationOptions::N_THREADS)
        .def_rw("Z_HEAT_MAX", &SimulationOptions::Z_HEAT_MAX)
        .def_rw("ZPRIME_STEP_FACTOR", &SimulationOptions::ZPRIME_STEP_FACTOR)
        .def_rw("SAMPLER_MIN_MASS", &SimulationOptions::SAMPLER_MIN_MASS)
        .def_rw("SAMPLER_BUFFER_FACTOR", &SimulationOptions::SAMPLER_BUFFER_FACTOR)
        .def_rw("N_COND_INTERP", &SimulationOptions::N_COND_INTERP)
        .def_rw("N_PROB_INTERP", &SimulationOptions::N_PROB_INTERP)
        .def_rw("MIN_LOGPROB", &SimulationOptions::MIN_LOGPROB)
        .def_rw("HALOMASS_CORRECTION", &SimulationOptions::HALOMASS_CORRECTION)
        .def_rw("PARKINSON_G0", &SimulationOptions::PARKINSON_G0)
        .def_rw("PARKINSON_y1", &SimulationOptions::PARKINSON_y1)
        .def_rw("PARKINSON_y2", &SimulationOptions::PARKINSON_y2)
        .def_rw("INITIAL_REDSHIFT", &SimulationOptions::INITIAL_REDSHIFT)
        .def_rw("DELTA_R_FACTOR", &SimulationOptions::DELTA_R_FACTOR)
        .def_rw("DENSITY_SMOOTH_RADIUS", &SimulationOptions::DENSITY_SMOOTH_RADIUS)
        .def_rw("DEXM_OPTIMIZE_MINMASS", &SimulationOptions::DEXM_OPTIMIZE_MINMASS)
        .def_rw("DEXM_R_OVERLAP", &SimulationOptions::DEXM_R_OVERLAP)
        .def_rw("CORR_STAR", &SimulationOptions::CORR_STAR)
        .def_rw("CORR_SFR", &SimulationOptions::CORR_SFR)
        .def_rw("CORR_LX", &SimulationOptions::CORR_LX)
        .def_rw("MIN_XE_FOR_NION_IN_TAUX", &SimulationOptions::MIN_XE_FOR_NION_IN_TAUX);

    // Bind MatterOptions
    nb::class_<MatterOptions>(m, "MatterOptions")
        .def(nb::init<>())
        .def_rw("USE_FFTW_WISDOM", &MatterOptions::USE_FFTW_WISDOM)
        .def_rw("PERTURB_ON_HIGH_RES", &MatterOptions::PERTURB_ON_HIGH_RES)
        .def_rw("MINIMIZE_MEMORY", &MatterOptions::MINIMIZE_MEMORY)
        .def_rw("KEEP_3D_VELOCITIES", &MatterOptions::KEEP_3D_VELOCITIES)
        .def_rw("DEXM_OPTIMIZE", &MatterOptions::DEXM_OPTIMIZE)
        .def_rw("SMOOTH_EVOLVED_DENSITY_FIELD", &MatterOptions::SMOOTH_EVOLVED_DENSITY_FIELD)
        .def_rw("HMF", &MatterOptions::HMF)
        .def_rw("V_CB_MODEL", &MatterOptions::V_CB_MODEL)
        .def_rw("POWER_SPECTRUM", &MatterOptions::POWER_SPECTRUM)
        .def_rw("USE_INTERPOLATION_TABLES", &MatterOptions::USE_INTERPOLATION_TABLES)
        .def_rw("PERTURB_ALGORITHM", &MatterOptions::PERTURB_ALGORITHM)
        .def_rw("FILTER", &MatterOptions::FILTER)
        .def_rw("HALO_FILTER", &MatterOptions::HALO_FILTER)
        .def_rw("SOURCE_MODEL", &MatterOptions::SOURCE_MODEL)
        .def_rw("SAMPLE_METHOD", &MatterOptions::SAMPLE_METHOD);

    // Bind AstroParams
    nb::class_<AstroParams>(m, "AstroParams")
        .def(nb::init<>())
        .def_rw("HII_EFF_FACTOR", &AstroParams::HII_EFF_FACTOR)
        .def_rw("F_STAR10_ACG", &AstroParams::F_STAR10_ACG)
        .def_rw("ALPHA_STAR_ACG", &AstroParams::ALPHA_STAR_ACG)
        .def_rw("ALPHA_STAR_MCG", &AstroParams::ALPHA_STAR_MCG)
        .def_rw("SIGMA_STAR", &AstroParams::SIGMA_STAR)
        .def_rw("UPPER_STELLAR_TURNOVER_MASS", &AstroParams::UPPER_STELLAR_TURNOVER_MASS)
        .def_rw("UPPER_STELLAR_TURNOVER_INDEX", &AstroParams::UPPER_STELLAR_TURNOVER_INDEX)
        .def_rw("F_STAR7_MCG", &AstroParams::F_STAR7_MCG)
        .def_rw("t_STAR", &AstroParams::t_STAR)
        .def_rw("SIGMA_SFR_INDEX", &AstroParams::SIGMA_SFR_INDEX)
        .def_rw("SIGMA_SFR_LIM", &AstroParams::SIGMA_SFR_LIM)
        .def_rw("LX_OVER_SFR_ACG", &AstroParams::LX_OVER_SFR_ACG)
        .def_rw("LX_OVER_SFR_MCG", &AstroParams::LX_OVER_SFR_MCG)
        .def_rw("SIGMA_LX", &AstroParams::SIGMA_LX)
        .def_rw("F_ESC10_ACG", &AstroParams::F_ESC10_ACG)
        .def_rw("ALPHA_ESC", &AstroParams::ALPHA_ESC)
        .def_rw("F_ESC7_MCG", &AstroParams::F_ESC7_MCG)
        .def_rw("T_RE", &AstroParams::T_RE)
        .def_rw("M_TURN_STELLAR_FEEDBACK", &AstroParams::M_TURN_STELLAR_FEEDBACK)
        .def_rw("R_BUBBLE_MAX", &AstroParams::R_BUBBLE_MAX)
        .def_rw("ION_Tvir_MIN", &AstroParams::ION_Tvir_MIN)
        .def_rw("F_H2_SHIELD", &AstroParams::F_H2_SHIELD)
        .def_rw("NU_X_THRESH", &AstroParams::NU_X_THRESH)
        .def_rw("X_RAY_SPEC_INDEX", &AstroParams::X_RAY_SPEC_INDEX)
        .def_rw("X_RAY_Tvir_MIN", &AstroParams::X_RAY_Tvir_MIN)
        .def_rw("A_LW", &AstroParams::A_LW)
        .def_rw("BETA_LW", &AstroParams::BETA_LW)
        .def_rw("A_VCB", &AstroParams::A_VCB)
        .def_rw("BETA_VCB", &AstroParams::BETA_VCB)
        .def_rw("V_CB_AVG_DEBUG", &AstroParams::V_CB_AVG_DEBUG)
        .def_rw("POP2_ION", &AstroParams::POP2_ION)
        .def_rw("POP3_ION", &AstroParams::POP3_ION)
        .def_rw("PHOTONCONS_CALIBRATION_END", &AstroParams::PHOTONCONS_CALIBRATION_END)
        .def_rw("CLUMPING_FACTOR", &AstroParams::CLUMPING_FACTOR)
        .def_rw("ALPHA_UVB", &AstroParams::ALPHA_UVB)
        .def_rw("R_MAX_TS", &AstroParams::R_MAX_TS)
        .def_rw("N_STEP_TS", &AstroParams::N_STEP_TS)
        .def_rw("DELTA_R_HII_FACTOR", &AstroParams::DELTA_R_HII_FACTOR)
        .def_rw("R_BUBBLE_MIN", &AstroParams::R_BUBBLE_MIN)
        .def_rw("MAX_DVDR", &AstroParams::MAX_DVDR)
        .def_rw("NU_X_MAX", &AstroParams::NU_X_MAX)
        .def_rw("NU_X_BAND_MAX", &AstroParams::NU_X_BAND_MAX);

    // Bind AstroOptions
    nb::class_<AstroOptions>(m, "AstroOptions")
        .def(nb::init<>())
        .def_rw("USE_MCGS", &AstroOptions::USE_MCGS)
        .def_rw("USE_X_RAY_HEATING", &AstroOptions::USE_X_RAY_HEATING)
        .def_rw("USE_CMB_HEATING", &AstroOptions::USE_CMB_HEATING)
        .def_rw("USE_LYA_HEATING", &AstroOptions::USE_LYA_HEATING)
        .def_rw("USE_TS_FLUCT", &AstroOptions::USE_TS_FLUCT)
        .def_rw("M_MIN_in_Mass", &AstroOptions::M_MIN_in_Mass)
        .def_rw("USE_EXP_FILTER", &AstroOptions::USE_EXP_FILTER)
        .def_rw("CELL_RECOMB", &AstroOptions::CELL_RECOMB)
        .def_rw("LYA_MULTIPLE_SCATTERING", &AstroOptions::LYA_MULTIPLE_SCATTERING)
        .def_rw("USE_ADIABATIC_FLUCTUATIONS", &AstroOptions::USE_ADIABATIC_FLUCTUATIONS)
        .def_rw("USE_UPPER_STELLAR_TURNOVER", &AstroOptions::USE_UPPER_STELLAR_TURNOVER)
        .def_rw("USE_METALLICITY", &AstroOptions::USE_METALLICITY)
        .def_rw("HALO_SCALING_RELATIONS_MEDIAN", &AstroOptions::HALO_SCALING_RELATIONS_MEDIAN)
        .def_rw("IONISE_ENTIRE_SPHERE", &AstroOptions::IONISE_ENTIRE_SPHERE)
        .def_rw("USE_REIONIZATION_PHOTOHEATING_FEEDBACK",
                &AstroOptions::USE_REIONIZATION_PHOTOHEATING_FEEDBACK)
        .def_rw("PHOTON_CONS_TYPE", &AstroOptions::PHOTON_CONS_TYPE)
        .def_rw("HII_FILTER", &AstroOptions::HII_FILTER)
        .def_rw("HEAT_FILTER", &AstroOptions::HEAT_FILTER)
        .def_rw("RECOMB_MODEL", &AstroOptions::RECOMB_MODEL)
        .def_rw("INTEGRATION_METHOD_ACGS", &AstroOptions::INTEGRATION_METHOD_ACGS)
        .def_rw("INTEGRATION_METHOD_MCGS", &AstroOptions::INTEGRATION_METHOD_MCGS);

    // Bind ConfigSettings
    nb::class_<ConfigSettings>(m, "ConfigSettings")
        .def(nb::init<>())
        .def_rw("HALO_CATALOG_MEM_FACTOR", &ConfigSettings::HALO_CATALOG_MEM_FACTOR)
        .def_rw("EXTRA_EMISSIVITY_FIELDS", &ConfigSettings::EXTRA_EMISSIVITY_FIELDS)
        .def("set_external_table_path",
             [](ConfigSettings& self, const std::string& path) {
                 copy_path(self.external_table_path, path, "external_table_path");
             })
        .def("get_external_table_path",
             [](ConfigSettings& self) { return std::string(self.external_table_path); })
        .def("set_wisdoms_path",
             [](ConfigSettings& self, const std::string& path) {
                 copy_path(self.wisdoms_path, path, "wisdoms_path");
             })
        .def("get_wisdoms_path",
             [](ConfigSettings& self) { return std::string(self.wisdoms_path); });

    // Bind Table1D
    nb::class_<Table1D>(m, "Table1D")
        .def(nb::init<>())
        .def_rw("size", &Table1D::size)
        .def("set_x_values",
             [](Table1D& self, nb::ndarray<double> array) { self.x_values = array.data(); })
        .def("set_y_values",
             [](Table1D& self, nb::ndarray<double> array) { self.y_values = array.data(); });

    // Bind CosmoTables
    nb::class_<CosmoTables>(m, "CosmoTables")
        .def(nb::init<>())
        .def_rw("ps_norm", &CosmoTables::ps_norm)
        .def_rw("USE_SIGMA_8", &CosmoTables::USE_SIGMA_8)
        .def_rw("V_CB_AVG", &CosmoTables::V_CB_AVG)
        .def("set_transfer_density",
             [](CosmoTables& self, Table1D* table) { self.transfer_density = table; })
        .def("set_transfer_vcb",
             [](CosmoTables& self, Table1D* table) { self.transfer_vcb = table; });

    // Output Struct Bindings
    // Bind InitialConditions
    nb::class_<InitialConditions>(m, "InitialConditions")
        .def(nb::init<>())
        .def("set_lowres_density",
             [](InitialConditions& self, nb::ndarray<float> array) {
                 self.lowres_density = array.data();
             })
        .def("set_lowres_vx", [](InitialConditions& self,
                                 nb::ndarray<float> array) { self.lowres_vx = array.data(); })
        .def("set_lowres_vy", [](InitialConditions& self,
                                 nb::ndarray<float> array) { self.lowres_vy = array.data(); })
        .def("set_lowres_vz", [](InitialConditions& self,
                                 nb::ndarray<float> array) { self.lowres_vz = array.data(); })
        .def("set_lowres_vx_2LPT",
             [](InitialConditions& self, nb::ndarray<float> array) {
                 self.lowres_vx_2LPT = array.data();
             })
        .def("set_lowres_vy_2LPT",
             [](InitialConditions& self, nb::ndarray<float> array) {
                 self.lowres_vy_2LPT = array.data();
             })
        .def("set_lowres_vz_2LPT",
             [](InitialConditions& self, nb::ndarray<float> array) {
                 self.lowres_vz_2LPT = array.data();
             })
        .def("set_hires_density",
             [](InitialConditions& self, nb::ndarray<float> array) {
                 self.hires_density = array.data();
             })
        .def("set_hires_vx", [](InitialConditions& self,
                                nb::ndarray<float> array) { self.hires_vx = array.data(); })
        .def("set_hires_vy", [](InitialConditions& self,
                                nb::ndarray<float> array) { self.hires_vy = array.data(); })
        .def("set_hires_vz", [](InitialConditions& self,
                                nb::ndarray<float> array) { self.hires_vz = array.data(); })
        .def("set_hires_vx_2LPT",
             [](InitialConditions& self, nb::ndarray<float> array) {
                 self.hires_vx_2LPT = array.data();
             })
        .def("set_hires_vy_2LPT",
             [](InitialConditions& self, nb::ndarray<float> array) {
                 self.hires_vy_2LPT = array.data();
             })
        .def("set_hires_vz_2LPT",
             [](InitialConditions& self, nb::ndarray<float> array) {
                 self.hires_vz_2LPT = array.data();
             })
        .def("set_lowres_vcb", [](InitialConditions& self, nb::ndarray<float> array) {
            self.lowres_vcb = array.data();
        });

    // Bind PerturbedField
    nb::class_<PerturbedField>(m, "PerturbedField")
        .def(nb::init<>())
        .def("set_density",
             [](PerturbedField& self, nb::ndarray<float> array) { self.density = array.data(); })
        .def("set_velocity_x",
             [](PerturbedField& self, nb::ndarray<float> array) { self.velocity_x = array.data(); })
        .def("set_velocity_y",
             [](PerturbedField& self, nb::ndarray<float> array) { self.velocity_y = array.data(); })
        .def("set_velocity_z", [](PerturbedField& self, nb::ndarray<float> array) {
            self.velocity_z = array.data();
        });

    // Bind HaloCatalog
    nb::class_<HaloCatalog>(m, "HaloCatalog")
        .def(nb::init<>())
        .def_rw("n_halos", &HaloCatalog::n_halos)
        .def_rw("buffer_size", &HaloCatalog::buffer_size)
        .def("set_halo_masses",
             [](HaloCatalog& self, nb::ndarray<float> array) { self.halo_masses = array.data(); })
        .def("set_halo_coords",
             [](HaloCatalog& self, nb::ndarray<float> array) { self.halo_coords = array.data(); })
        .def("set_star_rng",
             [](HaloCatalog& self, nb::ndarray<float> array) { self.star_rng = array.data(); })
        .def("set_sfr_rng",
             [](HaloCatalog& self, nb::ndarray<float> array) { self.sfr_rng = array.data(); })
        .def("set_xray_rng",
             [](HaloCatalog& self, nb::ndarray<float> array) { self.xray_rng = array.data(); });

    // Bind PerturbedHaloCatalog
    nb::class_<PerturbedHaloCatalog>(m, "PerturbedHaloCatalog")
        .def(nb::init<>())
        .def_rw("n_halos", &PerturbedHaloCatalog::n_halos)
        .def_rw("buffer_size", &PerturbedHaloCatalog::buffer_size)
        .def("set_halo_masses", [](PerturbedHaloCatalog& self,
                                   nb::ndarray<float> array) { self.halo_masses = array.data(); })
        .def("set_halo_coords", [](PerturbedHaloCatalog& self,
                                   nb::ndarray<float> array) { self.halo_coords = array.data(); })
        .def("set_sfr_acg", [](PerturbedHaloCatalog& self,
                               nb::ndarray<float> array) { self.sfr_acg = array.data(); })
        .def("set_stellar_masses_acg",
             [](PerturbedHaloCatalog& self, nb::ndarray<float> array) {
                 self.stellar_masses_acg = array.data();
             })
        .def("set_n_ion", [](PerturbedHaloCatalog& self,
                             nb::ndarray<float> array) { self.n_ion = array.data(); })
        .def("set_xray_luminosity",
             [](PerturbedHaloCatalog& self, nb::ndarray<float> array) {
                 self.xray_luminosity = array.data();
             })
        .def("set_fesc_weighted_sfr",
             [](PerturbedHaloCatalog& self, nb::ndarray<float> array) {
                 self.fesc_weighted_sfr = array.data();
             })
        .def("set_stellar_masses_mcg",
             [](PerturbedHaloCatalog& self, nb::ndarray<float> array) {
                 self.stellar_masses_mcg = array.data();
             })
        .def("set_sfr_mcg", [](PerturbedHaloCatalog& self, nb::ndarray<float> array) {
            self.sfr_mcg = array.data();
        });

    // Bind EmissivityFields (upstream's replacement for HaloBox)
    nb::class_<EmissivityFields>(m, "EmissivityFields")
        .def(nb::init<>())
        .def("set_halo_mass_density",
             [](EmissivityFields& self, nb::ndarray<float> array) {
                 self.halo_mass_density = array.data();
             })
        .def("set_stellar_mass_density_acg",
             [](EmissivityFields& self, nb::ndarray<float> array) {
                 self.stellar_mass_density_acg = array.data();
             })
        .def("set_stellar_mass_density_mcg",
             [](EmissivityFields& self, nb::ndarray<float> array) {
                 self.stellar_mass_density_mcg = array.data();
             })
        .def("set_halo_number", [](EmissivityFields& self,
                                   nb::ndarray<float> array) { self.halo_number = array.data(); })
        .def("set_n_ion",
             [](EmissivityFields& self, nb::ndarray<float> array) { self.n_ion = array.data(); })
        .def("set_sfrd_acg",
             [](EmissivityFields& self, nb::ndarray<float> array) { self.sfrd_acg = array.data(); })
        .def("set_xray_emissivity",
             [](EmissivityFields& self, nb::ndarray<float> array) {
                 self.xray_emissivity = array.data();
             })
        .def("set_sfrd_mcg",
             [](EmissivityFields& self, nb::ndarray<float> array) { self.sfrd_mcg = array.data(); })
        .def("set_fesc_weighted_sfrd",
             [](EmissivityFields& self, nb::ndarray<float> array) {
                 self.fesc_weighted_sfrd = array.data();
             })
        .def_rw("log10_mturn_acg_ave", &EmissivityFields::log10_mturn_acg_ave)
        .def_rw("log10_mturn_mcg_ave", &EmissivityFields::log10_mturn_mcg_ave);

    // Bind RadiationFieldsSetup (upstream's replacement, with RadiationFields, for
    // XraySourceBox and the shell set-up formerly inside ComputeTsBox)
    nb::class_<RadiationFieldsSetup>(m, "RadiationFieldsSetup")
        .def(nb::init<>())
        .def("set_R_values", [](RadiationFieldsSetup& self,
                                nb::ndarray<double> array) { self.R_values = array.data(); })
        .def("set_zpp_avg", [](RadiationFieldsSetup& self,
                               nb::ndarray<double> array) { self.zpp_avg = array.data(); })
        .def("set_zpp_edges", [](RadiationFieldsSetup& self,
                                 nb::ndarray<double> array) { self.zpp_edges = array.data(); })
        .def("set_filtered_sfrd_acg_for_lya",
             [](RadiationFieldsSetup& self, nb::ndarray<float> array) {
                 self.filtered_sfrd_acg_for_lya = array.data();
             })
        .def("set_filtered_xray_emissivity",
             [](RadiationFieldsSetup& self, nb::ndarray<float> array) {
                 self.filtered_xray_emissivity = array.data();
             })
        .def("set_filtered_sfrd_mcg_for_lya",
             [](RadiationFieldsSetup& self, nb::ndarray<float> array) {
                 self.filtered_sfrd_mcg_for_lya = array.data();
             })
        .def("set_filtered_sfrd_acg_for_lw",
             [](RadiationFieldsSetup& self, nb::ndarray<float> array) {
                 self.filtered_sfrd_acg_for_lw = array.data();
             })
        .def("set_filtered_sfrd_mcg_for_lw",
             [](RadiationFieldsSetup& self, nb::ndarray<float> array) {
                 self.filtered_sfrd_mcg_for_lw = array.data();
             })
        .def("set_freq_int_heat_tbl",
             [](RadiationFieldsSetup& self, nb::ndarray<double> array) {
                 self.freq_int_heat_tbl = array.data();
             })
        .def("set_freq_int_ion_tbl",
             [](RadiationFieldsSetup& self, nb::ndarray<double> array) {
                 self.freq_int_ion_tbl = array.data();
             })
        .def("set_freq_int_lya_tbl",
             [](RadiationFieldsSetup& self, nb::ndarray<double> array) {
                 self.freq_int_lya_tbl = array.data();
             })
        .def("set_freq_int_heat_tbl_diff",
             [](RadiationFieldsSetup& self, nb::ndarray<double> array) {
                 self.freq_int_heat_tbl_diff = array.data();
             })
        .def("set_freq_int_ion_tbl_diff",
             [](RadiationFieldsSetup& self, nb::ndarray<double> array) {
                 self.freq_int_ion_tbl_diff = array.data();
             })
        .def("set_freq_int_lya_tbl_diff",
             [](RadiationFieldsSetup& self, nb::ndarray<double> array) {
                 self.freq_int_lya_tbl_diff = array.data();
             })
        .def("set_inverse_diff", [](RadiationFieldsSetup& self,
                                    nb::ndarray<float> array) { self.inverse_diff = array.data(); })
        .def("set_inverse_val_box",
             [](RadiationFieldsSetup& self, nb::ndarray<float> array) {
                 self.inverse_val_box = array.data();
             })
        .def("set_m_xHII_low_box",
             [](RadiationFieldsSetup& self, nb::ndarray<int> array) {
                 self.m_xHII_low_box = array.data();
             })
        .def("set_lya_flux_continuum_injected_prefactor_acg",
             [](RadiationFieldsSetup& self, nb::ndarray<double> array) {
                 self.lya_flux_continuum_injected_prefactor_acg = array.data();
             })
        .def("set_lya_flux_continuum_injected_prefactor_mcg",
             [](RadiationFieldsSetup& self, nb::ndarray<double> array) {
                 self.lya_flux_continuum_injected_prefactor_mcg = array.data();
             })
        .def("set_lyw_flux_prefactor_acg",
             [](RadiationFieldsSetup& self, nb::ndarray<double> array) {
                 self.lyw_flux_prefactor_acg = array.data();
             })
        .def("set_lyw_flux_prefactor_mcg",
             [](RadiationFieldsSetup& self, nb::ndarray<double> array) {
                 self.lyw_flux_prefactor_mcg = array.data();
             })
        .def("set_lya_flux_continuum_prefactor_acg",
             [](RadiationFieldsSetup& self, nb::ndarray<double> array) {
                 self.lya_flux_continuum_prefactor_acg = array.data();
             })
        .def("set_lya_flux_injected_prefactor_acg",
             [](RadiationFieldsSetup& self, nb::ndarray<double> array) {
                 self.lya_flux_injected_prefactor_acg = array.data();
             })
        .def("set_lya_flux_continuum_prefactor_mcg",
             [](RadiationFieldsSetup& self, nb::ndarray<double> array) {
                 self.lya_flux_continuum_prefactor_mcg = array.data();
             })
        .def("set_lya_flux_injected_prefactor_mcg",
             [](RadiationFieldsSetup& self, nb::ndarray<double> array) {
                 self.lya_flux_injected_prefactor_mcg = array.data();
             })
        .def("set_ave_log10_MturnLW",
             [](RadiationFieldsSetup& self, nb::ndarray<double> array) {
                 self.ave_log10_MturnLW = array.data();
             })
        .def_rw("x_e_ave_zp", &RadiationFieldsSetup::x_e_ave_zp)
        .def_rw("Q_HI_zp", &RadiationFieldsSetup::Q_HI_zp)
        .def_rw("NO_LIGHT", &RadiationFieldsSetup::NO_LIGHT);

    // Bind RadiationFields
    nb::class_<RadiationFields>(m, "RadiationFields")
        .def(nb::init<>())
        .def("set_xray_heating_rate",
             [](RadiationFields& self, nb::ndarray<double> array) {
                 self.xray_heating_rate = array.data();
             })
        .def("set_xray_ionization_rate",
             [](RadiationFields& self, nb::ndarray<double> array) {
                 self.xray_ionization_rate = array.data();
             })
        .def("set_xray_lya_flux",
             [](RadiationFields& self, nb::ndarray<double> array) {
                 self.xray_lya_flux = array.data();
             })
        .def("set_lya_flux_continuum_injected",
             [](RadiationFields& self, nb::ndarray<double> array) {
                 self.lya_flux_continuum_injected = array.data();
             })
        .def("set_lya_flux_continuum",
             [](RadiationFields& self, nb::ndarray<double> array) {
                 self.lya_flux_continuum = array.data();
             })
        .def("set_lya_flux_injected",
             [](RadiationFields& self, nb::ndarray<double> array) {
                 self.lya_flux_injected = array.data();
             })
        .def("set_lyw_flux",
             [](RadiationFields& self, nb::ndarray<double> array) { self.lyw_flux = array.data(); })
        .def_rw("Q_HI", &RadiationFields::Q_HI);

    // Bind TsBox
    nb::class_<TsBox>(m, "TsBox")
        .def(nb::init<>())
        .def("set_spin_temperature",
             [](TsBox& self, nb::ndarray<float> array) { self.spin_temperature = array.data(); })
        .def("set_xray_ionised_fraction",
             [](TsBox& self, nb::ndarray<float> array) {
                 self.xray_ionised_fraction = array.data();
             })
        .def(
            "set_kinetic_temp_neutral",
            [](TsBox& self, nb::ndarray<float> array) { self.kinetic_temp_neutral = array.data(); })
        .def("set_J_21_LW",
             [](TsBox& self, nb::ndarray<float> array) { self.J_21_LW = array.data(); })
        .def_rw("Q_HI", &TsBox::Q_HI);

    // Bind IonizedBox
    nb::class_<IonizedBox>(m, "IonizedBox")
        .def(nb::init<>())
        .def_rw("nion_unconditional_acg", &IonizedBox::nion_unconditional_acg)
        .def_rw("nion_unconditional_mcg", &IonizedBox::nion_unconditional_mcg)
        .def_rw("log10_mturn_ave_acg", &IonizedBox::log10_mturn_ave_acg)
        .def_rw("log10_mturn_ave_mcg", &IonizedBox::log10_mturn_ave_mcg)
        .def("set_neutral_fraction",
             [](IonizedBox& self, nb::ndarray<float> array) {
                 self.neutral_fraction = array.data();
             })
        .def("set_ionisation_rate_G12",
             [](IonizedBox& self, nb::ndarray<float> array) {
                 self.ionisation_rate_G12 = array.data();
             })
        .def("set_mean_free_path",
             [](IonizedBox& self, nb::ndarray<float> array) { self.mean_free_path = array.data(); })
        .def("set_z_reion",
             [](IonizedBox& self, nb::ndarray<float> array) { self.z_reion = array.data(); })
        .def("set_cumulative_recombinations",
             [](IonizedBox& self, nb::ndarray<float> array) {
                 self.cumulative_recombinations = array.data();
             })
        .def("set_kinetic_temperature",
             [](IonizedBox& self, nb::ndarray<float> array) {
                 self.kinetic_temperature = array.data();
             })
        .def("set_nion_conditional_filtered_acg",
             [](IonizedBox& self, nb::ndarray<float> array) {
                 self.nion_conditional_filtered_acg = array.data();
             })
        .def("set_nion_conditional_filtered_mcg", [](IonizedBox& self, nb::ndarray<float> array) {
            self.nion_conditional_filtered_mcg = array.data();
        });

    // Bind BrightnessTemp
    nb::class_<BrightnessTemp>(m, "BrightnessTemp")
        .def(nb::init<>())
        .def("set_brightness_temp",
             [](BrightnessTemp& self, nb::ndarray<float> array) {
                 self.brightness_temp = array.data();
             })
        .def("set_tau_21",
             [](BrightnessTemp& self, nb::ndarray<float> array) { self.tau_21 = array.data(); });

    // Function Bindings
    // OutputStruct COMPUTE FUNCTIONS
    m.def("ComputeInitialConditions", &ComputeInitialConditions);
    m.def("ComputePerturbedField", &ComputePerturbedField);
    m.def("ComputeHaloCatalog", &ComputeHaloCatalog);
    m.def("ComputePerturbedHaloCatalog", &ComputePerturbedHaloCatalog);
    m.def("ComputeTsBox", &ComputeTsBox);
    m.def("ComputeIonizedBox", &ComputeIonizedBox);
    m.def("ComputeBrightnessTemp", &ComputeBrightnessTemp);
    m.def("ComputeEmissivityFields", &ComputeEmissivityFields);
    m.def("SetupRadiationFields", &SetupRadiationFields);
    m.def("UpdateRadiationFields", &UpdateRadiationFields);

    // PHOTON CONSERVATION MODEL FUNCTIONS
    m.def("InitialisePhotonCons", &InitialisePhotonCons);
    m.def("PhotonCons_Calibration",
          [](nb::ndarray<double> z_estimate, nb::ndarray<double> xH_estimate) {
              int n_spline = z_estimate.size();
              if (xH_estimate.size() != n_spline) {
                  throw std::runtime_error("Array sizes do not match the specified NSpline.");
              }
              int status = PhotonCons_Calibration(z_estimate.data(), xH_estimate.data(), n_spline);
              if (status != 0) {
                  throw std::runtime_error("PhotonCons_Calibration failed with status: " +
                                           std::to_string(status));
              }
          });
    m.def("ComputeZstart_PhotonCons", [](nb::ndarray<double> zstart) {
        if (zstart.size() != 1) {
            throw std::runtime_error("zstart array must have size 1.");
        }
        int status = ComputeZstart_PhotonCons(zstart.data());
        if (status != 0) {
            throw std::runtime_error("ComputeZstart_PhotonCons failed with status: " +
                                     std::to_string(status));
        }
    });
    m.def("adjust_redshifts_for_photoncons",
          [](double z_step_factor, nb::ndarray<float> redshift, nb::ndarray<float> stored_redshift,
             nb::ndarray<float> absolute_delta_z) {
              adjust_redshifts_for_photoncons(z_step_factor, redshift.data(),
                                              stored_redshift.data(), absolute_delta_z.data());
          });
    m.def("determine_deltaz_for_photoncons", &determine_deltaz_for_photoncons);
    m.def("ObtainPhotonConsData",
          [](nb::ndarray<double> z_at_Q_data, nb::ndarray<double> Q_data,
             nb::ndarray<int> Ndata_analytic, nb::ndarray<double> z_cal_data,
             nb::ndarray<double> nf_cal_data, nb::ndarray<int> Ndata_calibration,
             nb::ndarray<double> PhotonCons_NFdata, nb::ndarray<double> PhotonCons_deltaz,
             nb::ndarray<int> Ndata_PhotonCons) {
              if (Ndata_analytic.size() != 1 || Ndata_calibration.size() != 1 ||
                  Ndata_PhotonCons.size() != 1) {
                  throw std::runtime_error(
                      "Ndata_analytic, Ndata_calibration, and Ndata_PhotonCons must have size 1.");
              }
              int status = ObtainPhotonConsData(
                  z_at_Q_data.data(), Q_data.data(), Ndata_analytic.data(), z_cal_data.data(),
                  nf_cal_data.data(), Ndata_calibration.data(), PhotonCons_NFdata.data(),
                  PhotonCons_deltaz.data(), Ndata_PhotonCons.data());
              if (status != 0) {
                  throw std::runtime_error("ObtainPhotonConsData failed with status: " +
                                           std::to_string(status));
              }
          });
    m.def("FreePhotonConsMemory", &FreePhotonConsMemory);
    m.def("Free_cosmo_tables_global", &Free_cosmo_tables_global);
    m.def("set_alphacons_params", &set_alphacons_params);

    // Non-OutputStruct data products
    // ComputeLF(component, n_bins_mass, z_LF, M_TURNs_ACG, M_TURNs_MCG, M_uv_z, M_h_z, log10phi)
    // returns the C status code; the number of redshifts is taken from z_LF.
    m.def("ComputeLF",
          [](int component, size_t n_bins_mass, nb::ndarray<double> z_LF,
             nb::ndarray<double> M_TURNs_ACG, nb::ndarray<double> M_TURNs_MCG,
             nb::ndarray<double> M_uv_z, nb::ndarray<double> M_h_z, nb::ndarray<double> log10phi) {
              size_t n_redshifts = z_LF.size();
              if (M_TURNs_ACG.size() != n_redshifts || M_TURNs_MCG.size() != n_redshifts ||
                  M_uv_z.size() != n_redshifts * n_bins_mass ||
                  M_h_z.size() != n_redshifts * n_bins_mass ||
                  log10phi.size() != n_redshifts * n_bins_mass) {
                  throw std::runtime_error(
                      "ComputeLF: array size mismatch for " + std::to_string(n_redshifts) +
                      " redshifts and " + std::to_string(n_bins_mass) + " mass bins: M_TURNs_ACG " +
                      std::to_string(M_TURNs_ACG.size()) + ", M_TURNs_MCG " +
                      std::to_string(M_TURNs_MCG.size()) + ", M_uv_z " +
                      std::to_string(M_uv_z.size()) + ", M_h_z " + std::to_string(M_h_z.size()) +
                      ", log10phi " + std::to_string(log10phi.size()));
              }
              return ComputeLF(n_bins_mass, component, n_redshifts, z_LF.data(), M_TURNs_ACG.data(),
                               M_TURNs_MCG.data(), M_uv_z.data(), M_h_z.data(), log10phi.data());
          });
    m.def("ComputeTau",
          [](nb::ndarray<float> redshifts, nb::ndarray<float> global_xHI, float z_re_HeII) {
              size_t n_redshifts = redshifts.shape(0);
              if (global_xHI.shape(0) != n_redshifts) {
                  throw std::runtime_error("XHI array size" + std::to_string(global_xHI.shape(0)) +
                                           "does not match the number of redshifts." +
                                           std::to_string(n_redshifts));
              }
              return ComputeTau(n_redshifts, redshifts.data(), global_xHI.data(), z_re_HeII);
          });

    // Initialisation functions needed in the wrapper

    m.def("init_ps", &init_ps);
    m.def("init_heat", &init_heat);
    m.def("init_MHR", &init_MHR);
    m.def("CreateFFTWWisdoms", &CreateFFTWWisdoms);
    m.def("clean_fftw", &clean_fftw);
    m.def("test_dft_cube", &test_dft_cube);
    m.def("Broadcast_struct_global_noastro", &Broadcast_struct_global_noastro);
    m.def("Broadcast_struct_global_all", &Broadcast_struct_global_all);
    m.def("initialize_sigma_tables", &initialize_sigma_tables);
    m.def("initialise_GL", &initialise_GL);

    // Free memory routines
    m.def("destruct_heat", &destruct_heat);
    m.def("free_sigma_tables", &free_sigma_tables);
    m.def("free_ps", &free_ps);
    m.def("free_MHR", &free_MHR);

    // Integration routines
    // TODO: it may be a better choice to rewrite integral_wrappers in C++ directly
    m.def("get_sigma", [](nb::ndarray<double> mass_values, nb::ndarray<double> sigma_out,
                          nb::ndarray<double> dsigmasqdm_out) {
        size_t n_masses = mass_values.shape(0);
        if (sigma_out.shape(0) != n_masses || dsigmasqdm_out.shape(0) != n_masses) {
            throw std::runtime_error("Array sizes do not match the number of masses.");
        }
        get_sigma(n_masses, mass_values.data(), sigma_out.data(), dsigmasqdm_out.data());
    });

    m.def("get_condition_integrals",
          [](double redshift, double z_prev, nb::ndarray<double> cond_values,
             nb::ndarray<double> out_n_exp, nb::ndarray<double> out_m_exp) {
              size_t n_conditions = cond_values.shape(0);
              if (out_n_exp.shape(0) != n_conditions || out_m_exp.shape(0) != n_conditions) {
                  throw std::runtime_error("Array sizes do not match the number of conditions.");
              }
              get_condition_integrals(redshift, z_prev, n_conditions, cond_values.data(),
                                      out_n_exp.data(), out_m_exp.data());
          });

    m.def("get_halo_chmf_interval",
          [](double redshift, double z_prev, nb::ndarray<double> cond_values,
             nb::ndarray<double> lnM_lo, nb::ndarray<double> lnM_hi, nb::ndarray<double> out_n) {
              size_t n_conditions = cond_values.shape(0);
              size_t n_masslim = lnM_lo.shape(0);
              if (lnM_hi.shape(0) != n_masslim || out_n.shape(0) != n_conditions ||
                  out_n.shape(1) != n_masslim) {
                  throw std::runtime_error("Array sizes do not match the specified dimensions.");
              }
              get_halo_chmf_interval(redshift, z_prev, n_conditions, cond_values.data(), n_masslim,
                                     lnM_lo.data(), lnM_hi.data(), out_n.data());
          });

    m.def("get_halomass_at_probability",
          [](double redshift, double z_prev, nb::ndarray<double> cond_values,
             nb::ndarray<double> probabilities, nb::ndarray<double> out_mass) {
              size_t n_conditions = cond_values.shape(0) * cond_values.shape(1);
              if (probabilities.shape(0) * probabilities.shape(1) != n_conditions ||
                  out_mass.shape(0) * out_mass.shape(1) != n_conditions) {
                  throw std::runtime_error("Array sizes do not match the number of conditions.");
              }
              get_halomass_at_probability(redshift, z_prev, n_conditions, cond_values.data(),
                                          probabilities.data(), out_mass.data());
          });

    m.def("get_unconditional_sfrd",
          [](nb::ndarray<double> redshifts, nb::ndarray<double> log10_turnovers_acg,
             nb::ndarray<double> log10_turnovers_mcg, nb::ndarray<double> out_sfrd_acg,
             nb::ndarray<double> out_sfrd_mcg) {
              size_t n_redshift = redshifts.size();
              if (log10_turnovers_acg.size() != n_redshift ||
                  log10_turnovers_mcg.size() != n_redshift || out_sfrd_acg.size() != n_redshift ||
                  out_sfrd_mcg.size() != n_redshift) {
                  throw std::runtime_error("Array sizes do not match the number of redshifts.");
              }
              get_unconditional_sfrd(n_redshift, redshifts.data(), log10_turnovers_acg.data(),
                                     log10_turnovers_mcg.data(), out_sfrd_acg.data(),
                                     out_sfrd_mcg.data());
          });

    m.def("get_unconditional_nion",
          [](nb::ndarray<double> redshifts, nb::ndarray<double> log10_turnovers_acg,
             nb::ndarray<double> log10_turnovers_mcg, nb::ndarray<double> out_nion_acg,
             nb::ndarray<double> out_nion_mcg) {
              size_t n_redshift = redshifts.size();
              if (log10_turnovers_acg.size() != n_redshift ||
                  log10_turnovers_mcg.size() != n_redshift || out_nion_acg.size() != n_redshift ||
                  out_nion_mcg.size() != n_redshift) {
                  throw std::runtime_error("Array sizes do not match the number of redshifts.");
              }
              get_unconditional_nion(n_redshift, redshifts.data(), log10_turnovers_acg.data(),
                                     log10_turnovers_mcg.data(), out_nion_acg.data(),
                                     out_nion_mcg.data());
          });

    m.def("get_conditional_fcoll_eps",
          [](double redshift, double R, nb::ndarray<double> densities,
             nb::ndarray<double> out_fcoll, nb::ndarray<double> out_dfcoll) {
              size_t n_densities = densities.size();
              if (out_fcoll.size() != n_densities || out_dfcoll.size() != n_densities) {
                  throw std::runtime_error("Array sizes do not match the number of densities.");
              }
              get_conditional_fcoll_eps(redshift, R, n_densities, densities.data(),
                                        out_fcoll.data(), out_dfcoll.data());
          });

    m.def("get_conditional_sfrd",
          [](double redshift, double R, nb::ndarray<double> densities, double log10_mturn_acg,
             double log10_mturn_mcg, nb::ndarray<double> out_sfrd_acg,
             nb::ndarray<double> out_sfrd_mcg) {
              size_t n_densities = densities.size();
              if (out_sfrd_acg.size() != n_densities || out_sfrd_mcg.size() != n_densities) {
                  throw std::runtime_error("Array sizes do not match the number of densities.");
              }
              get_conditional_sfrd(redshift, R, n_densities, densities.data(), log10_mturn_acg,
                                   log10_mturn_mcg, out_sfrd_acg.data(), out_sfrd_mcg.data());
          });

    m.def("get_conditional_nion",
          [](double redshift, double R, nb::ndarray<double> densities, double log10_mturn_acg,
             double log10_mturn_mcg, nb::ndarray<double> out_nion_acg,
             nb::ndarray<double> out_nion_mcg) {
              size_t n_densities = densities.size();
              if (out_nion_acg.size() != n_densities || out_nion_mcg.size() != n_densities) {
                  throw std::runtime_error("Array sizes do not match the number of densities.");
              }
              get_conditional_nion(redshift, R, n_densities, densities.data(), log10_mturn_acg,
                                   log10_mturn_mcg, out_nion_acg.data(), out_nion_mcg.data());
          });

    m.def("get_conditional_xray_emissivity",
          [](double redshift, double R, nb::ndarray<double> densities, double log10_mturn_acg,
             double log10_mturn_mcg, nb::ndarray<double> out_xray) {
              size_t n_densities = densities.size();
              if (out_xray.size() != n_densities) {
                  throw std::runtime_error("Array sizes do not match the number of densities.");
              }
              get_conditional_xray_emissivity(redshift, R, n_densities, densities.data(),
                                              log10_mturn_acg, log10_mturn_mcg, out_xray.data());
          });

    // Error framework testing
    m.def("SomethingThatCatches", &SomethingThatCatches);
    m.def("FunctionThatCatches", [](bool sub_func, bool pass, nb::ndarray<double> answer) {
        return FunctionThatCatches(sub_func, pass, answer.data());
    });
    m.def("FunctionThatThrows", &FunctionThatThrows);

    // Test outputs for specific models
    m.def("single_test_sample",
          [](unsigned long long int seed, nb::ndarray<float> conditions,
             nb::ndarray<float> cond_crd, double z_out, double z_in, nb::ndarray<int> out_n_tot,
             nb::ndarray<int> out_n_cell, nb::ndarray<double> out_n_exp,
             nb::ndarray<double> out_m_cell, nb::ndarray<double> out_m_exp,
             nb::ndarray<float> out_halo_masses, nb::ndarray<float> out_halo_coords) {
              size_t n_condition = conditions.shape(0);
              if (cond_crd.shape(0) != n_condition || cond_crd.shape(1) != 3) {
                  throw std::runtime_error("cond_crd must have shape (n_condition, 3).");
              }
              if (out_n_cell.shape(0) != n_condition || out_n_exp.shape(0) != n_condition ||
                  out_m_cell.shape(0) != n_condition || out_m_exp.shape(0) != n_condition) {
                  throw std::runtime_error("Output arrays must match the number of conditions.");
              }
              int status = single_test_sample(seed, n_condition, conditions.data(), cond_crd.data(),
                                              z_out, z_in, out_n_tot.data(), out_n_cell.data(),
                                              out_n_exp.data(), out_m_cell.data(), out_m_exp.data(),
                                              out_halo_masses.data(), out_halo_coords.data());
              if (status != 0) {
                  throw std::runtime_error("single_test_sample failed with status: " +
                                           std::to_string(status));
              }
          });

    // test_halo_props writes 11 properties per halo (EmissivityFields.c, test_halo_props).
    m.def("test_halo_props", [](double redshift, nb::ndarray<float> vcb_grid,
                                nb::ndarray<float> J21_LW_grid, nb::ndarray<float> z_re_grid,
                                nb::ndarray<float> Gamma12_ion_grid, nb::ndarray<float> halo_masses,
                                nb::ndarray<float> halo_coords, nb::ndarray<float> star_rng,
                                nb::ndarray<float> sfr_rng, nb::ndarray<float> xray_rng,
                                nb::ndarray<float> halo_props_out) {
        const size_t n_props = 11;
        size_t n_halos = halo_masses.size();
        if (halo_coords.size() != 3 * n_halos || star_rng.size() != n_halos ||
            sfr_rng.size() != n_halos || xray_rng.size() != n_halos ||
            halo_props_out.size() != n_props * n_halos) {
            throw std::runtime_error("test_halo_props: array sizes do not match " +
                                     std::to_string(n_halos) + " halos: halo_coords " +
                                     std::to_string(halo_coords.size()) + " (want 3 per halo)" +
                                     ", star_rng " + std::to_string(star_rng.size()) +
                                     ", sfr_rng " + std::to_string(sfr_rng.size()) + ", xray_rng " +
                                     std::to_string(xray_rng.size()) + ", halo_props_out " +
                                     std::to_string(halo_props_out.size()) + " (want 11 per halo)");
        }
        int status = test_halo_props(redshift, vcb_grid.data(), J21_LW_grid.data(),
                                     z_re_grid.data(), Gamma12_ion_grid.data(), n_halos,
                                     halo_masses.data(), halo_coords.data(), star_rng.data(),
                                     sfr_rng.data(), xray_rng.data(), halo_props_out.data());
        if (status != 0) {
            throw std::runtime_error("test_halo_props failed with status: " +
                                     std::to_string(status));
        }
    });

    m.def("test_filter", [](nb::ndarray<float> input_box, double R, double R_param, double R_star,
                            int filter_flag, nb::ndarray<double> result) {
        size_t n_elements = input_box.size();
        if (result.size() != n_elements) {
            throw std::runtime_error("result array must have the same size as input_box.");
        }
        int status = test_filter(input_box.data(), R, R_param, R_star, filter_flag, result.data());
        if (status != 0) {
            throw std::runtime_error("test_filter failed with status: " + std::to_string(status));
        }
    });

    // Multiple-scattering filter helpers (used by tests/test_filtering.py)
    m.def("compute_mu_for_multiple_scattering", &compute_mu_for_multiple_scattering);
    m.def("compute_eta_for_multiple_scattering", &compute_eta_for_multiple_scattering);
    m.def("hyper_2F3", &hyper_2F3);
    m.def("test_alpha_for_multiple_scattering", &test_alpha_for_multiple_scattering);
    m.def("test_beta_for_multiple_scattering", &test_beta_for_multiple_scattering);
    m.def("test_alpha_for_multiple_scattering_straight_line_limit",
          &test_alpha_for_multiple_scattering_straight_line_limit);
    m.def("test_beta_for_multiple_scattering_straight_line_limit",
          &test_beta_for_multiple_scattering_straight_line_limit);

    // Functions required to access cosmology & mass functions directly
    m.def("dicke", &dicke);
    m.def("sigma_z0", &sigma_z0);
    m.def("dsigmasqdm_z0", &dsigmasqdm_z0);
    m.def("power_in_k", &power_in_k);
    m.def("power_in_vcb", &power_in_vcb);
    m.def("get_delta_crit", &get_delta_crit);
    m.def("atomic_cooling_threshold", &atomic_cooling_threshold);
    m.def("molecular_cooling_threshold_with_feedbacks",
          &molecular_cooling_threshold_with_feedbacks);
    m.def("reionization_feedback", &reionization_feedback);
    m.def("unconditional_hmf", &unconditional_hmf);
    m.def("conditional_hmf", &conditional_hmf);
    m.def("expected_nhalo", &expected_nhalo);
    // compute_mturns returns the two turnover masses (ACG, MCG) as a tuple instead of
    // writing them through pointers.
    m.def("compute_mturns", [](double z, float J_21_LW, float vcb, float Gamma12, float z_reion) {
        float M_turn_acg, M_turn_mcg;
        compute_mturns(z, J_21_LW, vcb, Gamma12, z_reion, &M_turn_acg, &M_turn_mcg);
        return nb::make_tuple(M_turn_acg, M_turn_mcg);
    });

    m.def(
        "get_config_settings", []() -> ConfigSettings& { return config_settings; },
        nb::rv_policy::reference);

    // photon_cons_allocated is a C-side bool tracking whether the photon
    // conservation globals are live. Previously this was bound with
    // `m.attr("photon_cons_allocated") = nb::cast(&photon_cons_allocated)`
    // which captured the value at module load and never tracked changes.
    // Expose explicit getter/setter functions so the Python wrapper can
    // read and mutate the C global faithfully.
    m.def("get_photon_cons_allocated", []() { return photon_cons_allocated; });
    m.def("set_photon_cons_allocated", [](bool value) { photon_cons_allocated = value; });
}
