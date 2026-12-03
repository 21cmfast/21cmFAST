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

// Arrays passed to C. C receives a bare pointer and reads or writes the memory in C order,
// so an array must be C-contiguous, in CPU memory and of exactly the element type that C
// declares. Every array argument is also bound with array_arg(), which stops nanobind from
// converting a mismatched array into a temporary copy: C would write its results into the
// copy, and a struct would keep a pointer to the copy after it was freed. A mismatched array
// therefore raises TypeError; CFFI refused such arrays too. The arrays that C only reads are
// declared const, so that read-only arrays are accepted for them.
template <typename T>
using carray = nb::ndarray<T, nb::c_contig, nb::device::cpu>;

// An array argument that nanobind may not convert.
static nb::arg array_arg(const char* name) { return nb::arg(name).noconvert(); }

// The C prototypes take plain pointers, also for the arrays they only read.
template <typename T>
static T* input_data(const carray<const T>& array) {
    return const_cast<T*>(array.data());
}

// A setter that points an array field of a C struct at the memory of an array. The struct
// keeps only the pointer: the Python object that owns the array must keep it alive.
template <typename Struct, typename T>
static auto array_setter(T* Struct::* field) {
    return [field](Struct& self, carray<T> array) { self.*field = array.data(); };
}

// C takes each array as a flat run of elements, so the binding checks the number of
// elements, whatever the shape of the array.
template <typename Array>
static void require_size(const Array& array, size_t size, const char* function, const char* name) {
    if (array.size() != size) {
        throw std::invalid_argument(std::string(function) + ": " + name + " has " +
                                    std::to_string(array.size()) + " elements, not " +
                                    std::to_string(size));
    }
}

// Copy a Python string into one of ConfigSettings' fixed-size path buffers, which hold any
// path the system allows, refusing strings that would not fit rather than overrunning the
// buffer.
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
        .def("set_x_values", array_setter(&Table1D::x_values), array_arg("array"))
        .def("set_y_values", array_setter(&Table1D::y_values), array_arg("array"));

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
        .def("set_lowres_density", array_setter(&InitialConditions::lowres_density),
             array_arg("array"))
        .def("set_lowres_vx", array_setter(&InitialConditions::lowres_vx), array_arg("array"))
        .def("set_lowres_vy", array_setter(&InitialConditions::lowres_vy), array_arg("array"))
        .def("set_lowres_vz", array_setter(&InitialConditions::lowres_vz), array_arg("array"))
        .def("set_lowres_vx_2LPT", array_setter(&InitialConditions::lowres_vx_2LPT),
             array_arg("array"))
        .def("set_lowres_vy_2LPT", array_setter(&InitialConditions::lowres_vy_2LPT),
             array_arg("array"))
        .def("set_lowres_vz_2LPT", array_setter(&InitialConditions::lowres_vz_2LPT),
             array_arg("array"))
        .def("set_hires_density", array_setter(&InitialConditions::hires_density),
             array_arg("array"))
        .def("set_hires_vx", array_setter(&InitialConditions::hires_vx), array_arg("array"))
        .def("set_hires_vy", array_setter(&InitialConditions::hires_vy), array_arg("array"))
        .def("set_hires_vz", array_setter(&InitialConditions::hires_vz), array_arg("array"))
        .def("set_hires_vx_2LPT", array_setter(&InitialConditions::hires_vx_2LPT),
             array_arg("array"))
        .def("set_hires_vy_2LPT", array_setter(&InitialConditions::hires_vy_2LPT),
             array_arg("array"))
        .def("set_hires_vz_2LPT", array_setter(&InitialConditions::hires_vz_2LPT),
             array_arg("array"))
        .def("set_lowres_vcb", array_setter(&InitialConditions::lowres_vcb), array_arg("array"));

    // Bind PerturbedField
    nb::class_<PerturbedField>(m, "PerturbedField")
        .def(nb::init<>())
        .def("set_density", array_setter(&PerturbedField::density), array_arg("array"))
        .def("set_velocity_x", array_setter(&PerturbedField::velocity_x), array_arg("array"))
        .def("set_velocity_y", array_setter(&PerturbedField::velocity_y), array_arg("array"))
        .def("set_velocity_z", array_setter(&PerturbedField::velocity_z), array_arg("array"));

    // Bind HaloCatalog
    nb::class_<HaloCatalog>(m, "HaloCatalog")
        .def(nb::init<>())
        .def_rw("n_halos", &HaloCatalog::n_halos)
        .def_rw("buffer_size", &HaloCatalog::buffer_size)
        .def("set_halo_masses", array_setter(&HaloCatalog::halo_masses), array_arg("array"))
        .def("set_halo_coords", array_setter(&HaloCatalog::halo_coords), array_arg("array"))
        .def("set_star_rng", array_setter(&HaloCatalog::star_rng), array_arg("array"))
        .def("set_sfr_rng", array_setter(&HaloCatalog::sfr_rng), array_arg("array"))
        .def("set_xray_rng", array_setter(&HaloCatalog::xray_rng), array_arg("array"));

    // Bind PerturbedHaloCatalog
    nb::class_<PerturbedHaloCatalog>(m, "PerturbedHaloCatalog")
        .def(nb::init<>())
        .def_rw("n_halos", &PerturbedHaloCatalog::n_halos)
        .def_rw("buffer_size", &PerturbedHaloCatalog::buffer_size)
        .def("set_halo_masses", array_setter(&PerturbedHaloCatalog::halo_masses),
             array_arg("array"))
        .def("set_halo_coords", array_setter(&PerturbedHaloCatalog::halo_coords),
             array_arg("array"))
        .def("set_sfr_acg", array_setter(&PerturbedHaloCatalog::sfr_acg), array_arg("array"))
        .def("set_stellar_masses_acg", array_setter(&PerturbedHaloCatalog::stellar_masses_acg),
             array_arg("array"))
        .def("set_n_ion", array_setter(&PerturbedHaloCatalog::n_ion), array_arg("array"))
        .def("set_xray_luminosity", array_setter(&PerturbedHaloCatalog::xray_luminosity),
             array_arg("array"))
        .def("set_fesc_weighted_sfr", array_setter(&PerturbedHaloCatalog::fesc_weighted_sfr),
             array_arg("array"))
        .def("set_stellar_masses_mcg", array_setter(&PerturbedHaloCatalog::stellar_masses_mcg),
             array_arg("array"))
        .def("set_sfr_mcg", array_setter(&PerturbedHaloCatalog::sfr_mcg), array_arg("array"));

    // Bind EmissivityFields (upstream's replacement for HaloBox)
    nb::class_<EmissivityFields>(m, "EmissivityFields")
        .def(nb::init<>())
        .def("set_halo_mass_density", array_setter(&EmissivityFields::halo_mass_density),
             array_arg("array"))
        .def("set_stellar_mass_density_acg",
             array_setter(&EmissivityFields::stellar_mass_density_acg), array_arg("array"))
        .def("set_stellar_mass_density_mcg",
             array_setter(&EmissivityFields::stellar_mass_density_mcg), array_arg("array"))
        .def("set_halo_number", array_setter(&EmissivityFields::halo_number), array_arg("array"))
        .def("set_n_ion", array_setter(&EmissivityFields::n_ion), array_arg("array"))
        .def("set_sfrd_acg", array_setter(&EmissivityFields::sfrd_acg), array_arg("array"))
        .def("set_xray_emissivity", array_setter(&EmissivityFields::xray_emissivity),
             array_arg("array"))
        .def("set_sfrd_mcg", array_setter(&EmissivityFields::sfrd_mcg), array_arg("array"))
        .def("set_fesc_weighted_sfrd", array_setter(&EmissivityFields::fesc_weighted_sfrd),
             array_arg("array"))
        .def_rw("log10_mturn_acg_ave", &EmissivityFields::log10_mturn_acg_ave)
        .def_rw("log10_mturn_mcg_ave", &EmissivityFields::log10_mturn_mcg_ave);

    // Bind RadiationFieldsSetup (upstream's replacement, with RadiationFields, for
    // XraySourceBox and the shell set-up formerly inside ComputeTsBox)
    nb::class_<RadiationFieldsSetup>(m, "RadiationFieldsSetup")
        .def(nb::init<>())
        .def("set_R_values", array_setter(&RadiationFieldsSetup::R_values), array_arg("array"))
        .def("set_zpp_avg", array_setter(&RadiationFieldsSetup::zpp_avg), array_arg("array"))
        .def("set_zpp_edges", array_setter(&RadiationFieldsSetup::zpp_edges), array_arg("array"))
        .def("set_filtered_sfrd_acg_for_lya",
             array_setter(&RadiationFieldsSetup::filtered_sfrd_acg_for_lya), array_arg("array"))
        .def("set_filtered_xray_emissivity",
             array_setter(&RadiationFieldsSetup::filtered_xray_emissivity), array_arg("array"))
        .def("set_filtered_sfrd_mcg_for_lya",
             array_setter(&RadiationFieldsSetup::filtered_sfrd_mcg_for_lya), array_arg("array"))
        .def("set_filtered_sfrd_acg_for_lw",
             array_setter(&RadiationFieldsSetup::filtered_sfrd_acg_for_lw), array_arg("array"))
        .def("set_filtered_sfrd_mcg_for_lw",
             array_setter(&RadiationFieldsSetup::filtered_sfrd_mcg_for_lw), array_arg("array"))
        .def("set_freq_int_heat_tbl", array_setter(&RadiationFieldsSetup::freq_int_heat_tbl),
             array_arg("array"))
        .def("set_freq_int_ion_tbl", array_setter(&RadiationFieldsSetup::freq_int_ion_tbl),
             array_arg("array"))
        .def("set_freq_int_lya_tbl", array_setter(&RadiationFieldsSetup::freq_int_lya_tbl),
             array_arg("array"))
        .def("set_freq_int_heat_tbl_diff",
             array_setter(&RadiationFieldsSetup::freq_int_heat_tbl_diff), array_arg("array"))
        .def("set_freq_int_ion_tbl_diff",
             array_setter(&RadiationFieldsSetup::freq_int_ion_tbl_diff), array_arg("array"))
        .def("set_freq_int_lya_tbl_diff",
             array_setter(&RadiationFieldsSetup::freq_int_lya_tbl_diff), array_arg("array"))
        .def("set_inverse_diff", array_setter(&RadiationFieldsSetup::inverse_diff),
             array_arg("array"))
        .def("set_inverse_val_box", array_setter(&RadiationFieldsSetup::inverse_val_box),
             array_arg("array"))
        .def("set_m_xHII_low_box", array_setter(&RadiationFieldsSetup::m_xHII_low_box),
             array_arg("array"))
        .def("set_lya_flux_continuum_injected_prefactor_acg",
             array_setter(&RadiationFieldsSetup::lya_flux_continuum_injected_prefactor_acg),
             array_arg("array"))
        .def("set_lya_flux_continuum_injected_prefactor_mcg",
             array_setter(&RadiationFieldsSetup::lya_flux_continuum_injected_prefactor_mcg),
             array_arg("array"))
        .def("set_lyw_flux_prefactor_acg",
             array_setter(&RadiationFieldsSetup::lyw_flux_prefactor_acg), array_arg("array"))
        .def("set_lyw_flux_prefactor_mcg",
             array_setter(&RadiationFieldsSetup::lyw_flux_prefactor_mcg), array_arg("array"))
        .def("set_lya_flux_continuum_prefactor_acg",
             array_setter(&RadiationFieldsSetup::lya_flux_continuum_prefactor_acg),
             array_arg("array"))
        .def("set_lya_flux_injected_prefactor_acg",
             array_setter(&RadiationFieldsSetup::lya_flux_injected_prefactor_acg),
             array_arg("array"))
        .def("set_lya_flux_continuum_prefactor_mcg",
             array_setter(&RadiationFieldsSetup::lya_flux_continuum_prefactor_mcg),
             array_arg("array"))
        .def("set_lya_flux_injected_prefactor_mcg",
             array_setter(&RadiationFieldsSetup::lya_flux_injected_prefactor_mcg),
             array_arg("array"))
        .def("set_ave_log10_MturnLW", array_setter(&RadiationFieldsSetup::ave_log10_MturnLW),
             array_arg("array"))
        .def_rw("x_e_ave_zp", &RadiationFieldsSetup::x_e_ave_zp)
        .def_rw("Q_HI_zp", &RadiationFieldsSetup::Q_HI_zp)
        .def_rw("NO_LIGHT", &RadiationFieldsSetup::NO_LIGHT);

    // Bind RadiationFields
    nb::class_<RadiationFields>(m, "RadiationFields")
        .def(nb::init<>())
        .def("set_xray_heating_rate", array_setter(&RadiationFields::xray_heating_rate),
             array_arg("array"))
        .def("set_xray_ionization_rate", array_setter(&RadiationFields::xray_ionization_rate),
             array_arg("array"))
        .def("set_xray_lya_flux", array_setter(&RadiationFields::xray_lya_flux), array_arg("array"))
        .def("set_lya_flux_continuum_injected",
             array_setter(&RadiationFields::lya_flux_continuum_injected), array_arg("array"))
        .def("set_lya_flux_continuum", array_setter(&RadiationFields::lya_flux_continuum),
             array_arg("array"))
        .def("set_lya_flux_injected", array_setter(&RadiationFields::lya_flux_injected),
             array_arg("array"))
        .def("set_lyw_flux", array_setter(&RadiationFields::lyw_flux), array_arg("array"))
        .def_rw("Q_HI", &RadiationFields::Q_HI);

    // Bind TsBox
    nb::class_<TsBox>(m, "TsBox")
        .def(nb::init<>())
        .def("set_spin_temperature", array_setter(&TsBox::spin_temperature), array_arg("array"))
        .def("set_xray_ionised_fraction", array_setter(&TsBox::xray_ionised_fraction),
             array_arg("array"))
        .def("set_kinetic_temp_neutral", array_setter(&TsBox::kinetic_temp_neutral),
             array_arg("array"))
        .def("set_J_21_LW", array_setter(&TsBox::J_21_LW), array_arg("array"))
        .def_rw("Q_HI", &TsBox::Q_HI);

    // Bind IonizedBox
    nb::class_<IonizedBox>(m, "IonizedBox")
        .def(nb::init<>())
        .def_rw("nion_unconditional_acg", &IonizedBox::nion_unconditional_acg)
        .def_rw("nion_unconditional_mcg", &IonizedBox::nion_unconditional_mcg)
        .def_rw("log10_mturn_ave_acg", &IonizedBox::log10_mturn_ave_acg)
        .def_rw("log10_mturn_ave_mcg", &IonizedBox::log10_mturn_ave_mcg)
        .def("set_neutral_fraction", array_setter(&IonizedBox::neutral_fraction),
             array_arg("array"))
        .def("set_ionisation_rate_G12", array_setter(&IonizedBox::ionisation_rate_G12),
             array_arg("array"))
        .def("set_mean_free_path", array_setter(&IonizedBox::mean_free_path), array_arg("array"))
        .def("set_z_reion", array_setter(&IonizedBox::z_reion), array_arg("array"))
        .def("set_cumulative_recombinations", array_setter(&IonizedBox::cumulative_recombinations),
             array_arg("array"))
        .def("set_kinetic_temperature", array_setter(&IonizedBox::kinetic_temperature),
             array_arg("array"))
        .def("set_nion_conditional_filtered_acg",
             array_setter(&IonizedBox::nion_conditional_filtered_acg), array_arg("array"))
        .def("set_nion_conditional_filtered_mcg",
             array_setter(&IonizedBox::nion_conditional_filtered_mcg), array_arg("array"));

    // Bind BrightnessTemp
    nb::class_<BrightnessTemp>(m, "BrightnessTemp")
        .def(nb::init<>())
        .def("set_brightness_temp", array_setter(&BrightnessTemp::brightness_temp),
             array_arg("array"))
        .def("set_tau_21", array_setter(&BrightnessTemp::tau_21), array_arg("array"));

    // Function Bindings
    // The bindings given release_gil let other Python threads run while C works, as CFFI did
    // for every call. Each of them touches no Python object once its arguments are converted.
    const auto release_gil = nb::call_guard<nb::gil_scoped_release>();

    // A function whose C version returns a status code returns that code unchanged, as it
    // did under CFFI, and the Python wrapper turns a non-zero code into the matching
    // py21cmfast exception (_process_exitcode in wrapper/exceptions.py). The binding itself
    // raises only for arguments that C could not use safely.

    // OutputStruct COMPUTE FUNCTIONS
    m.def("ComputeInitialConditions", &ComputeInitialConditions, release_gil);
    m.def("ComputePerturbedField", &ComputePerturbedField, release_gil);
    m.def("ComputeHaloCatalog", &ComputeHaloCatalog, release_gil);
    m.def("ComputePerturbedHaloCatalog", &ComputePerturbedHaloCatalog, release_gil);
    m.def("ComputeTsBox", &ComputeTsBox, release_gil);
    m.def("ComputeIonizedBox", &ComputeIonizedBox, release_gil);
    m.def("ComputeBrightnessTemp", &ComputeBrightnessTemp, release_gil);
    m.def("ComputeEmissivityFields", &ComputeEmissivityFields, release_gil);
    m.def("SetupRadiationFields", &SetupRadiationFields, release_gil);
    m.def("UpdateRadiationFields", &UpdateRadiationFields, release_gil);

    // PHOTON CONSERVATION MODEL FUNCTIONS
    m.def("InitialisePhotonCons", &InitialisePhotonCons, release_gil);
    m.def(
        "PhotonCons_Calibration",
        [](carray<const double> z_estimate, carray<const double> xH_estimate) {
            size_t n_spline = z_estimate.size();
            require_size(xH_estimate, n_spline, "PhotonCons_Calibration", "xH_estimate");
            return PhotonCons_Calibration(input_data(z_estimate), input_data(xH_estimate),
                                          n_spline);
        },
        array_arg("z_estimate"), array_arg("xH_estimate"), release_gil);
    m.def(
        "ComputeZstart_PhotonCons",
        [](carray<double> zstart) {
            require_size(zstart, 1, "ComputeZstart_PhotonCons", "zstart");
            return ComputeZstart_PhotonCons(zstart.data());
        },
        array_arg("zstart"), release_gil);
    m.def(
        "adjust_redshifts_for_photoncons",
        [](double z_step_factor, carray<float> redshift, carray<float> stored_redshift,
           carray<float> absolute_delta_z) {
            require_size(redshift, 1, "adjust_redshifts_for_photoncons", "redshift");
            require_size(stored_redshift, 1, "adjust_redshifts_for_photoncons", "stored_redshift");
            require_size(absolute_delta_z, 1, "adjust_redshifts_for_photoncons",
                         "absolute_delta_z");
            adjust_redshifts_for_photoncons(z_step_factor, redshift.data(), stored_redshift.data(),
                                            absolute_delta_z.data());
        },
        nb::arg("z_step_factor"), array_arg("redshift"), array_arg("stored_redshift"),
        array_arg("absolute_delta_z"));
    m.def("determine_deltaz_for_photoncons", &determine_deltaz_for_photoncons, release_gil);
    m.def(
        "ObtainPhotonConsData",
        [](carray<double> z_at_Q_data, carray<double> Q_data, carray<int> Ndata_analytic,
           carray<double> z_cal_data, carray<double> nf_cal_data, carray<int> Ndata_calibration,
           carray<double> PhotonCons_NFdata, carray<double> PhotonCons_deltaz,
           carray<int> Ndata_PhotonCons) {
            require_size(Ndata_analytic, 1, "ObtainPhotonConsData", "Ndata_analytic");
            require_size(Ndata_calibration, 1, "ObtainPhotonConsData", "Ndata_calibration");
            require_size(Ndata_PhotonCons, 1, "ObtainPhotonConsData", "Ndata_PhotonCons");
            return ObtainPhotonConsData(z_at_Q_data.data(), Q_data.data(), Ndata_analytic.data(),
                                        z_cal_data.data(), nf_cal_data.data(),
                                        Ndata_calibration.data(), PhotonCons_NFdata.data(),
                                        PhotonCons_deltaz.data(), Ndata_PhotonCons.data());
        },
        array_arg("z_at_Q_data"), array_arg("Q_data"), array_arg("Ndata_analytic"),
        array_arg("z_cal_data"), array_arg("nf_cal_data"), array_arg("Ndata_calibration"),
        array_arg("PhotonCons_NFdata"), array_arg("PhotonCons_deltaz"),
        array_arg("Ndata_PhotonCons"));
    m.def("FreePhotonConsMemory", &FreePhotonConsMemory);
    m.def("Free_cosmo_tables_global", &Free_cosmo_tables_global);
    m.def("set_alphacons_params", &set_alphacons_params);

    // Non-OutputStruct data products
    // ComputeLF(component, n_bins_mass, z_LF, M_TURNs_ACG, M_TURNs_MCG, M_uv_z, M_h_z, log10phi)
    // returns the C status code; the number of redshifts is taken from z_LF.
    m.def(
        "ComputeLF",
        [](int component, size_t n_bins_mass, carray<const double> z_LF,
           carray<const double> M_TURNs_ACG, carray<const double> M_TURNs_MCG,
           carray<double> M_uv_z, carray<double> M_h_z, carray<double> log10phi) {
            size_t n_redshifts = z_LF.size();
            require_size(M_TURNs_ACG, n_redshifts, "ComputeLF", "M_TURNs_ACG");
            require_size(M_TURNs_MCG, n_redshifts, "ComputeLF", "M_TURNs_MCG");
            require_size(M_uv_z, n_redshifts * n_bins_mass, "ComputeLF", "M_uv_z");
            require_size(M_h_z, n_redshifts * n_bins_mass, "ComputeLF", "M_h_z");
            require_size(log10phi, n_redshifts * n_bins_mass, "ComputeLF", "log10phi");
            return ComputeLF(n_bins_mass, component, n_redshifts, input_data(z_LF),
                             input_data(M_TURNs_ACG), input_data(M_TURNs_MCG), M_uv_z.data(),
                             M_h_z.data(), log10phi.data());
        },
        nb::arg("component"), nb::arg("n_bins_mass"), array_arg("z_LF"), array_arg("M_TURNs_ACG"),
        array_arg("M_TURNs_MCG"), array_arg("M_uv_z"), array_arg("M_h_z"), array_arg("log10phi"),
        release_gil);
    m.def(
        "ComputeTau",
        [](carray<const float> redshifts, carray<const float> global_xHI, float z_re_HeII) {
            size_t n_redshifts = redshifts.size();
            if (n_redshifts == 0) {
                throw std::invalid_argument("ComputeTau: redshifts is empty");
            }
            require_size(global_xHI, n_redshifts, "ComputeTau", "global_xHI");
            return ComputeTau(n_redshifts, input_data(redshifts), input_data(global_xHI),
                              z_re_HeII);
        },
        array_arg("redshifts"), array_arg("global_xHI"), nb::arg("z_re_HeII"), release_gil);

    // Initialisation functions needed in the wrapper

    m.def("init_ps", &init_ps, release_gil);
    m.def("init_heat", &init_heat, release_gil);
    m.def("init_MHR", &init_MHR, release_gil);
    m.def("CreateFFTWWisdoms", &CreateFFTWWisdoms, release_gil);
    m.def("clean_fftw", &clean_fftw);
    m.def("test_dft_cube", &test_dft_cube, release_gil);
    m.def("Broadcast_struct_global_noastro", &Broadcast_struct_global_noastro);
    m.def("Broadcast_struct_global_all", &Broadcast_struct_global_all);
    m.def("initialize_sigma_tables", &initialize_sigma_tables, release_gil);
    m.def("initialise_GL", &initialise_GL, release_gil);

    // Free memory routines
    m.def("destruct_heat", &destruct_heat);
    m.def("free_sigma_tables", &free_sigma_tables);
    m.def("free_ps", &free_ps);
    m.def("free_MHR", &free_MHR);

    // Integration routines
    // TODO: it may be a better choice to rewrite integral_wrappers in C++ directly
    m.def(
        "get_sigma",
        [](carray<const double> mass_values, carray<double> sigma_out,
           carray<double> dsigmasqdm_out) {
            size_t n_masses = mass_values.size();
            require_size(sigma_out, n_masses, "get_sigma", "sigma_out");
            require_size(dsigmasqdm_out, n_masses, "get_sigma", "dsigmasqdm_out");
            get_sigma(n_masses, input_data(mass_values), sigma_out.data(), dsigmasqdm_out.data());
        },
        array_arg("mass_values"), array_arg("sigma_out"), array_arg("dsigmasqdm_out"), release_gil);

    m.def(
        "get_condition_integrals",
        [](double redshift, double z_prev, carray<const double> cond_values,
           carray<double> out_n_exp, carray<double> out_m_exp) {
            size_t n_conditions = cond_values.size();
            require_size(out_n_exp, n_conditions, "get_condition_integrals", "out_n_exp");
            require_size(out_m_exp, n_conditions, "get_condition_integrals", "out_m_exp");
            get_condition_integrals(redshift, z_prev, n_conditions, input_data(cond_values),
                                    out_n_exp.data(), out_m_exp.data());
        },
        nb::arg("redshift"), nb::arg("z_prev"), array_arg("cond_values"), array_arg("out_n_exp"),
        array_arg("out_m_exp"), release_gil);

    m.def(
        "get_halo_chmf_interval",
        [](double redshift, double z_prev, carray<const double> cond_values,
           carray<const double> lnM_lo, carray<const double> lnM_hi, carray<double> out_n) {
            size_t n_conditions = cond_values.size();
            size_t n_masslim = lnM_lo.size();
            require_size(lnM_hi, n_masslim, "get_halo_chmf_interval", "lnM_hi");
            require_size(out_n, n_conditions * n_masslim, "get_halo_chmf_interval", "out_n");
            get_halo_chmf_interval(redshift, z_prev, n_conditions, input_data(cond_values),
                                   n_masslim, input_data(lnM_lo), input_data(lnM_hi), out_n.data());
        },
        nb::arg("redshift"), nb::arg("z_prev"), array_arg("cond_values"), array_arg("lnM_lo"),
        array_arg("lnM_hi"), array_arg("out_n"), release_gil);

    m.def(
        "get_halomass_at_probability",
        [](double redshift, double z_prev, carray<const double> cond_values,
           carray<const double> probabilities, carray<double> out_mass) {
            size_t n_conditions = cond_values.size();
            require_size(probabilities, n_conditions, "get_halomass_at_probability",
                         "probabilities");
            require_size(out_mass, n_conditions, "get_halomass_at_probability", "out_mass");
            get_halomass_at_probability(redshift, z_prev, n_conditions, input_data(cond_values),
                                        input_data(probabilities), out_mass.data());
        },
        nb::arg("redshift"), nb::arg("z_prev"), array_arg("cond_values"),
        array_arg("probabilities"), array_arg("out_mass"), release_gil);

    m.def(
        "get_unconditional_sfrd",
        [](carray<const double> redshifts, carray<const double> log10_turnovers_acg,
           carray<const double> log10_turnovers_mcg, carray<double> out_sfrd_acg,
           carray<double> out_sfrd_mcg) {
            size_t n_redshift = redshifts.size();
            const char* fn = "get_unconditional_sfrd";
            require_size(log10_turnovers_acg, n_redshift, fn, "log10_turnovers_acg");
            require_size(log10_turnovers_mcg, n_redshift, fn, "log10_turnovers_mcg");
            require_size(out_sfrd_acg, n_redshift, fn, "out_sfrd_acg");
            require_size(out_sfrd_mcg, n_redshift, fn, "out_sfrd_mcg");
            get_unconditional_sfrd(n_redshift, input_data(redshifts),
                                   input_data(log10_turnovers_acg), input_data(log10_turnovers_mcg),
                                   out_sfrd_acg.data(), out_sfrd_mcg.data());
        },
        array_arg("redshifts"), array_arg("log10_turnovers_acg"), array_arg("log10_turnovers_mcg"),
        array_arg("out_sfrd_acg"), array_arg("out_sfrd_mcg"), release_gil);

    m.def(
        "get_unconditional_nion",
        [](carray<const double> redshifts, carray<const double> log10_turnovers_acg,
           carray<const double> log10_turnovers_mcg, carray<double> out_nion_acg,
           carray<double> out_nion_mcg) {
            size_t n_redshift = redshifts.size();
            const char* fn = "get_unconditional_nion";
            require_size(log10_turnovers_acg, n_redshift, fn, "log10_turnovers_acg");
            require_size(log10_turnovers_mcg, n_redshift, fn, "log10_turnovers_mcg");
            require_size(out_nion_acg, n_redshift, fn, "out_nion_acg");
            require_size(out_nion_mcg, n_redshift, fn, "out_nion_mcg");
            get_unconditional_nion(n_redshift, input_data(redshifts),
                                   input_data(log10_turnovers_acg), input_data(log10_turnovers_mcg),
                                   out_nion_acg.data(), out_nion_mcg.data());
        },
        array_arg("redshifts"), array_arg("log10_turnovers_acg"), array_arg("log10_turnovers_mcg"),
        array_arg("out_nion_acg"), array_arg("out_nion_mcg"), release_gil);

    m.def(
        "get_conditional_fcoll_eps",
        [](double redshift, double R, carray<const double> densities, carray<double> out_fcoll,
           carray<double> out_dfcoll) {
            size_t n_densities = densities.size();
            require_size(out_fcoll, n_densities, "get_conditional_fcoll_eps", "out_fcoll");
            require_size(out_dfcoll, n_densities, "get_conditional_fcoll_eps", "out_dfcoll");
            get_conditional_fcoll_eps(redshift, R, n_densities, input_data(densities),
                                      out_fcoll.data(), out_dfcoll.data());
        },
        nb::arg("redshift"), nb::arg("R"), array_arg("densities"), array_arg("out_fcoll"),
        array_arg("out_dfcoll"), release_gil);

    m.def(
        "get_conditional_sfrd",
        [](double redshift, double R, carray<const double> densities, double log10_mturn_acg,
           double log10_mturn_mcg, carray<double> out_sfrd_acg, carray<double> out_sfrd_mcg) {
            size_t n_densities = densities.size();
            require_size(out_sfrd_acg, n_densities, "get_conditional_sfrd", "out_sfrd_acg");
            require_size(out_sfrd_mcg, n_densities, "get_conditional_sfrd", "out_sfrd_mcg");
            get_conditional_sfrd(redshift, R, n_densities, input_data(densities), log10_mturn_acg,
                                 log10_mturn_mcg, out_sfrd_acg.data(), out_sfrd_mcg.data());
        },
        nb::arg("redshift"), nb::arg("R"), array_arg("densities"), nb::arg("log10_mturn_acg"),
        nb::arg("log10_mturn_mcg"), array_arg("out_sfrd_acg"), array_arg("out_sfrd_mcg"),
        release_gil);

    m.def(
        "get_conditional_nion",
        [](double redshift, double R, carray<const double> densities, double log10_mturn_acg,
           double log10_mturn_mcg, carray<double> out_nion_acg, carray<double> out_nion_mcg) {
            size_t n_densities = densities.size();
            require_size(out_nion_acg, n_densities, "get_conditional_nion", "out_nion_acg");
            require_size(out_nion_mcg, n_densities, "get_conditional_nion", "out_nion_mcg");
            get_conditional_nion(redshift, R, n_densities, input_data(densities), log10_mturn_acg,
                                 log10_mturn_mcg, out_nion_acg.data(), out_nion_mcg.data());
        },
        nb::arg("redshift"), nb::arg("R"), array_arg("densities"), nb::arg("log10_mturn_acg"),
        nb::arg("log10_mturn_mcg"), array_arg("out_nion_acg"), array_arg("out_nion_mcg"),
        release_gil);

    m.def(
        "get_conditional_xray_emissivity",
        [](double redshift, double R, carray<const double> densities, double log10_mturn_acg,
           double log10_mturn_mcg, carray<double> out_xray) {
            size_t n_densities = densities.size();
            require_size(out_xray, n_densities, "get_conditional_xray_emissivity", "out_xray");
            get_conditional_xray_emissivity(redshift, R, n_densities, input_data(densities),
                                            log10_mturn_acg, log10_mturn_mcg, out_xray.data());
        },
        nb::arg("redshift"), nb::arg("R"), array_arg("densities"), nb::arg("log10_mturn_acg"),
        nb::arg("log10_mturn_mcg"), array_arg("out_xray"), release_gil);

    // Error framework testing
    m.def("SomethingThatCatches", &SomethingThatCatches);
    m.def(
        "FunctionThatCatches",
        [](bool sub_func, bool pass, carray<double> answer) {
            require_size(answer, 1, "FunctionThatCatches", "answer");
            return FunctionThatCatches(sub_func, pass, answer.data());
        },
        nb::arg("sub_func"), nb::arg("pass"), array_arg("answer"));
    m.def("FunctionThatThrows", &FunctionThatThrows);

    // Test outputs for specific models
    m.def(
        "single_test_sample",
        [](unsigned long long int seed, carray<const float> conditions,
           carray<const float> cond_crd, double z_out, double z_in, carray<int> out_n_tot,
           carray<int> out_n_cell, carray<double> out_n_exp, carray<double> out_m_cell,
           carray<double> out_m_exp, carray<float> out_halo_masses, carray<float> out_halo_coords) {
            size_t n_condition = conditions.size();
            const char* fn = "single_test_sample";
            require_size(cond_crd, 3 * n_condition, fn, "cond_crd");
            require_size(out_n_tot, 1, fn, "out_n_tot");
            require_size(out_n_cell, n_condition, fn, "out_n_cell");
            require_size(out_n_exp, n_condition, fn, "out_n_exp");
            require_size(out_m_cell, n_condition, fn, "out_m_cell");
            require_size(out_m_exp, n_condition, fn, "out_m_exp");
            require_size(out_halo_coords, 3 * out_halo_masses.size(), fn, "out_halo_coords");
            return single_test_sample(
                seed, n_condition, input_data(conditions), input_data(cond_crd), z_out, z_in,
                out_n_tot.data(), out_n_cell.data(), out_n_exp.data(), out_m_cell.data(),
                out_m_exp.data(), out_halo_masses.data(), out_halo_coords.data());
        },
        nb::arg("seed"), array_arg("conditions"), array_arg("cond_crd"), nb::arg("z_out"),
        nb::arg("z_in"), array_arg("out_n_tot"), array_arg("out_n_cell"), array_arg("out_n_exp"),
        array_arg("out_m_cell"), array_arg("out_m_exp"), array_arg("out_halo_masses"),
        array_arg("out_halo_coords"), release_gil);

    // test_halo_props writes 11 properties per halo (EmissivityFields.c, test_halo_props).
    m.def(
        "test_halo_props",
        [](double redshift, carray<const float> vcb_grid, carray<const float> J21_LW_grid,
           carray<const float> z_re_grid, carray<const float> Gamma12_ion_grid,
           carray<const float> halo_masses, carray<const float> halo_coords,
           carray<const float> star_rng, carray<const float> sfr_rng, carray<const float> xray_rng,
           carray<float> halo_props_out) {
            const size_t n_props = 11;
            size_t n_halos = halo_masses.size();
            const char* fn = "test_halo_props";
            require_size(halo_coords, 3 * n_halos, fn, "halo_coords");
            require_size(star_rng, n_halos, fn, "star_rng");
            require_size(sfr_rng, n_halos, fn, "sfr_rng");
            require_size(xray_rng, n_halos, fn, "xray_rng");
            require_size(halo_props_out, n_props * n_halos, fn, "halo_props_out");
            return test_halo_props(redshift, input_data(vcb_grid), input_data(J21_LW_grid),
                                   input_data(z_re_grid), input_data(Gamma12_ion_grid), n_halos,
                                   input_data(halo_masses), input_data(halo_coords),
                                   input_data(star_rng), input_data(sfr_rng), input_data(xray_rng),
                                   halo_props_out.data());
        },
        nb::arg("redshift"), array_arg("vcb_grid"), array_arg("J21_LW_grid"),
        array_arg("z_re_grid"), array_arg("Gamma12_ion_grid"), array_arg("halo_masses"),
        array_arg("halo_coords"), array_arg("star_rng"), array_arg("sfr_rng"),
        array_arg("xray_rng"), array_arg("halo_props_out"), release_gil);

    m.def(
        "test_filter",
        [](carray<const float> input_box, double R, double R_param, double R_star, int filter_flag,
           carray<double> result) {
            require_size(result, input_box.size(), "test_filter", "result");
            return test_filter(input_data(input_box), R, R_param, R_star, filter_flag,
                               result.data());
        },
        array_arg("input_box"), nb::arg("R"), nb::arg("R_param"), nb::arg("R_star"),
        nb::arg("filter_flag"), array_arg("result"), release_gil);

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

    // Under CFFI the C functions were reached as py21cmfast.c_21cmfast.lib, and code outside
    // this package imports them that way: `from py21cmfast.c_21cmfast import lib`. The module
    // is its own `lib`, so that import keeps working. (CFFI's `ffi` object has no
    // counterpart.)
    m.attr("lib") = m;
}
