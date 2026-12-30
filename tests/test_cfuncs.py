"""Test the wrapper functions which access the C-backend, but not though an OutputStruct compute() method."""

import re
from collections.abc import Callable
from contextlib import nullcontext

import matplotlib as mpl
import numpy as np
import pytest
from hmf import MassFunction

import py21cmfast as p21c
from py21cmfast.wrapper import cfuncs as cf


@pytest.fixture(scope="module")
def default_input_struct_lc_mcgs(default_input_struct_lc):
    """A default input struct with mcgs turned on."""
    return default_input_struct_lc.evolve_input_structs(
        USE_MCGS=True,
        V_CB_MODEL="AVG-DEBUG",
        RECOMB_MODEL="inhomogeneous",
        R_BUBBLE_MAX=50.0,
        USE_TS_FLUCT=True,
        M_TURN_STELLAR_FEEDBACK=5.0,
        USE_REIONIZATION_PHOTOHEATING_FEEDBACK=True,
    )


@pytest.fixture(scope="module")
def default_global_evolution(default_input_struct_lc_mcgs):
    """A default global signal (with mcgs)."""
    return p21c.run_global_evolution(inputs=default_input_struct_lc_mcgs)


@pytest.mark.parametrize("what_to_use", ["lightcone", "global_evolution", "nothing"])
def test_run_lf(
    default_input_struct_lc,
    default_input_struct_lc_mcgs,
    lc,
    default_global_evolution,
    what_to_use,
):
    inputs = default_input_struct_lc
    lightcone = lc if what_to_use == "lightcone" else None
    global_evolution = (
        default_global_evolution if what_to_use == "global_evolution" else None
    )
    # Without MCGs, the default component="both" warns and falls back to ACGs.
    with pytest.warns(
        UserWarning, match=r"^USE_MCGS is False, so only ACG LFs are computed\."
    ):
        *_, lf = p21c.compute_luminosity_function(
            inputs=inputs,
            redshifts=[7, 8, 9],
            nbins=100,
            lightcone=lightcone,
            global_evolution=global_evolution,
        )
    assert np.all(lf[~np.isnan(lf)] > -30)
    assert lf.shape == (3, 100)

    # Check that memory is in-tact and a second run also works:
    _muv, _mhalo, lf2 = p21c.compute_luminosity_function(
        inputs=inputs,
        redshifts=[7, 8, 9],
        nbins=100,
        lightcone=lightcone,
        global_evolution=global_evolution,
        component="acg",
    )
    assert lf2.shape == (3, 100)
    assert np.allclose(lf2[~np.isnan(lf2)], lf[~np.isnan(lf)])

    _muv_mcg, _mhalo_mcg, lf_mcg = p21c.compute_luminosity_function(
        redshifts=[7, 8, 9],
        nbins=100,
        lightcone=lightcone,
        global_evolution=global_evolution,
        component="mcg",
        inputs=default_input_struct_lc_mcgs,
    )
    assert np.all(lf_mcg[~np.isnan(lf_mcg)] > -30)
    assert lf_mcg.shape == (3, 100)

    # Test component="both" to cover the combined ACG+MCG luminosity function
    _muv_both, _mhalo_both, lf_both = p21c.compute_luminosity_function(
        redshifts=[7, 8, 9],
        nbins=100,
        lightcone=lightcone,
        global_evolution=global_evolution,
        component="both",
        inputs=default_input_struct_lc_mcgs,
    )
    assert np.all(lf_both[~np.isnan(lf_both)] > -30)
    assert lf_both.shape == (3, 100)


def test_run_tau():
    inputs = p21c.InputParameters(random_seed=9)
    tau = p21c.compute_tau(
        redshifts=[7, 8, 9],
        global_xHI=[0.1, 0.2, 0.3],
        inputs=inputs,
        z_re_HeII=3.0,
    )

    assert tau


def test_bad_input_for_expected_nhalo(default_input_struct):
    """Test the expected_nhalo cannot be evaluated if the halo model is not discrete."""
    with pytest.raises(
        ValueError, match="SOURCE_MODEL must have a discrete halo model"
    ):
        cf.get_expected_nhalo(redshift=8.0, inputs=default_input_struct)


def test_bad_integral_inputs(default_input_struct):
    # make arrays with different shapes
    redshifts = np.linspace(6, 35, num=20)
    lnM_base = np.linspace(7, 13, num=30)
    densities = np.linspace(-1, 3, num=25)

    with pytest.raises(ValueError, match="The shapes of redshifts and"):
        cf.get_molecular_cooling_threshold_with_feedbacks(
            inputs=default_input_struct,
            redshifts=redshifts,
            J_LW_21=densities,
            v_cb=redshifts,
        )

    with pytest.raises(ValueError, match="The shapes of redshifts and"):
        cf.compute_mturns(
            inputs=default_input_struct,
            redshifts=redshifts,
            J_LW_21=redshifts,
            v_cb=redshifts,
            ionisation_rate_G12=redshifts,
            z_reion=densities,
        )

    with pytest.raises(ValueError, match="the shapes of"):
        cf.integrate_chmf_interval(
            inputs=default_input_struct,
            redshift=redshifts[0],
            lnm_lower=lnM_base,
            lnm_upper=lnM_base[1:],
            cond_values=densities,
        )

    with pytest.raises(ValueError, match="the shapes of"):
        cf.evaluate_inverse_table(
            inputs=default_input_struct,
            redshift=redshifts[0],
            cond_array=densities,
            probabilities=np.ones(len(densities) - 1),
        )

    with pytest.raises(
        ValueError, match="Halo masses and rng shapes must be identical"
    ):
        cf.convert_halo_properties(
            inputs=default_input_struct,
            redshift=redshifts[0],
            halo_masses=np.zeros(10),
            star_rng=np.zeros(10),
            sfr_rng=np.zeros(10),
            xray_rng=np.zeros(11),
        )

    with pytest.raises(ValueError, match="halo_coords must be of shape"):
        cf.convert_halo_properties(
            inputs=default_input_struct,
            redshift=redshifts[0],
            halo_masses=np.zeros(10),
            halo_coords=np.zeros((10, 2)),
            star_rng=np.zeros(10),
            sfr_rng=np.zeros(10),
            xray_rng=np.zeros(10),
        )

    with pytest.raises(
        ValueError,
        match=re.escape("The shape of vcb_grid is inconsistent with HII_DIM^3!"),
    ):
        cf.convert_halo_properties(
            inputs=default_input_struct,
            redshift=redshifts[0],
            halo_masses=np.zeros(10),
            halo_coords=np.zeros((10, 3)),
            star_rng=np.zeros(10),
            sfr_rng=np.zeros(10),
            xray_rng=np.zeros(10),
            vcb_grid=np.zeros((10, 10, 10)),
        )

    with pytest.raises(
        ValueError,
        match="halo_coords must be provided if USE_MCGS or USE_REIONIZATION_PHOTOHEATING_FEEDBACK is True",
    ):
        cf.convert_halo_properties(
            inputs=default_input_struct.with_logspaced_redshifts().evolve_input_structs(
                USE_MCGS=True,
                RECOMB_MODEL="inhomogeneous",
                R_BUBBLE_MAX=50.0,
                USE_TS_FLUCT=True,
                V_CB_MODEL="AVG-DEBUG",
                M_TURN_STELLAR_FEEDBACK=5.0,
            ),
            redshift=redshifts[0],
            halo_masses=np.zeros(10),
            star_rng=np.zeros(10),
            sfr_rng=np.zeros(10),
            xray_rng=np.zeros(10),
        )

    with pytest.raises(
        ValueError,
        match="vcb_grid must be provided if USE_MCGS is True and V_CB_MODEL is 'FLUCTS'",
    ):
        cf.convert_halo_properties(
            inputs=default_input_struct.with_logspaced_redshifts().evolve_input_structs(
                USE_MCGS=True,
                RECOMB_MODEL="inhomogeneous",
                R_BUBBLE_MAX=50.0,
                USE_TS_FLUCT=True,
                V_CB_MODEL="FLUCTS",
                POWER_SPECTRUM="CLASS",
                K_MAX_FOR_CLASS=1.0,
                M_TURN_STELLAR_FEEDBACK=5.0,
            ),
            redshift=redshifts[0],
            halo_masses=np.zeros(10),
            halo_coords=np.zeros((10, 3)),
            star_rng=np.zeros(10),
            sfr_rng=np.zeros(10),
            xray_rng=np.zeros(10),
            J_21_LW_grid=np.zeros((35, 35, 35)),
        )

    with pytest.raises(
        ValueError,
        match="J_21_LW_grid must be provided if USE_MCGS is True",
    ):
        cf.convert_halo_properties(
            inputs=default_input_struct.with_logspaced_redshifts().evolve_input_structs(
                USE_MCGS=True,
                RECOMB_MODEL="inhomogeneous",
                R_BUBBLE_MAX=50.0,
                USE_TS_FLUCT=True,
                V_CB_MODEL="FLUCTS",
                POWER_SPECTRUM="CLASS",
                K_MAX_FOR_CLASS=1.0,
                M_TURN_STELLAR_FEEDBACK=5.0,
            ),
            redshift=redshifts[0],
            halo_masses=np.zeros(10),
            halo_coords=np.zeros((10, 3)),
            star_rng=np.zeros(10),
            sfr_rng=np.zeros(10),
            xray_rng=np.zeros(10),
            vcb_grid=np.zeros((35, 35, 35)),
        )

    with pytest.raises(
        ValueError,
        match="Gamma12_grid must be provided if USE_REIONIZATION_PHOTOHEATING_FEEDBACK is True",
    ):
        cf.convert_halo_properties(
            inputs=default_input_struct.evolve_input_structs(
                USE_REIONIZATION_PHOTOHEATING_FEEDBACK=True,
            ),
            redshift=redshifts[0],
            halo_masses=np.zeros(10),
            halo_coords=np.zeros((10, 3)),
            star_rng=np.zeros(10),
            sfr_rng=np.zeros(10),
            xray_rng=np.zeros(10),
            z_re_grid=np.zeros((35, 35, 35)),
        )

    with pytest.raises(
        ValueError,
        match="z_re_grid must be provided if USE_REIONIZATION_PHOTOHEATING_FEEDBACK is True",
    ):
        cf.convert_halo_properties(
            inputs=default_input_struct.evolve_input_structs(
                USE_REIONIZATION_PHOTOHEATING_FEEDBACK=True,
            ),
            redshift=redshifts[0],
            halo_masses=np.zeros(10),
            halo_coords=np.zeros((10, 3)),
            star_rng=np.zeros(10),
            sfr_rng=np.zeros(10),
            xray_rng=np.zeros(10),
            Gamma12_grid=np.zeros((35, 35, 35)),
        )


@pytest.mark.parametrize("hmf_model", ["PS", "ST"])
@pytest.mark.parametrize("ps_model", ["EH", "BBKS"])
@pytest.mark.xfail(reason="pending proper comparison between 21cmFAST and hmf")
def test_matterfield_statistics(default_input_struct, hmf_model, ps_model, plt):
    redshift = 8.0
    hmf_map = {
        "PS": "PS",
        "ST": "SMT",
    }
    transfer_map = {
        "EH": "EH_NoBAO",
        "BBKS": "BBKS",
    }

    if ps_model == "BBKS":
        t_params = {"use_sugiyama_baryons": True, "use_liddle_baryons": False}
    else:
        t_params = {}

    if hmf_model == "PS":
        hmf_params = {}
    elif hmf_model == "ST":
        hmf_params = {"a": 0.73, "p": 0.175, "A": 0.353}

    comparison_mf = MassFunction(
        z=redshift,
        Mmin=7,
        Mmax=16,
        hmf_model=hmf_map[hmf_model],
        hmf_params=hmf_params,
        transfer_model=transfer_map[ps_model],
        transfer_params=t_params,
        delta_c=1.68,  # hmf default is 1.686
    )

    inputs = default_input_struct.clone(
        cosmo_params=p21c.CosmoParams.from_astropy(
            comparison_mf.cosmo,
            SIGMA_8=comparison_mf.sigma_8,
            POWER_INDEX=comparison_mf.n,
        ),
    ).evolve_input_structs(
        POWER_SPECTRUM=ps_model,
        HMF=hmf_model,
        USE_INTERPOLATION_TABLES="no-interpolation",
    )
    h = inputs.cosmo_params.cosmo.h

    hmf_vals = cf.return_uhmf_value(
        inputs=inputs,
        redshift=redshift,
        mass_values=comparison_mf.m / h,
    )

    sigma_vals, dsigmasq_vals = cf.evaluate_sigma(
        inputs=inputs,
        masses=comparison_mf.m / h,
    )

    power_vals = cf.get_matter_power_values(
        inputs=inputs,
        k_values=comparison_mf.k * h,
    )

    mass_dens = (
        inputs.cosmo_params.cosmo.critical_density(0).to("M_sun Mpc^-3").value
        * inputs.cosmo_params.cosmo.Om0
    )

    if plt == mpl.pyplot:
        make_matterfield_comparison_plot(
            comparison_mf.m / h,
            comparison_mf.k * h,
            [
                comparison_mf.dndlnm * (h**3),
                comparison_mf._sigma_0,
                -comparison_mf._dlnsdlnm * comparison_mf._sigma_0 / comparison_mf.m * h,
                comparison_mf._power0 / (h**3),
            ],
            [
                hmf_vals * mass_dens,
                sigma_vals,
                -dsigmasq_vals / (2 * sigma_vals),
                power_vals,
            ],
            plt,
        )

    # check matter power spectrum
    np.testing.assert_allclose(power_vals, comparison_mf._power0 / (h**3), rtol=1e-3)
    # check sigma(M)
    np.testing.assert_allclose(sigma_vals, comparison_mf._sigma_0, rtol=1e-3)
    # check dSigma/dM
    np.testing.assert_allclose(
        dsigmasq_vals / (2 * sigma_vals),
        comparison_mf._dlnsdlnm * comparison_mf._sigma_0 / comparison_mf.m * h,
        rtol=1e-3,
    )
    # check mass function
    np.testing.assert_allclose(
        mass_dens * hmf_vals, comparison_mf.dndlnm * (h**3), rtol=1e-3
    )


# REED07 and YUNG24 trigger the advisory for mass functions other than PS/ST/Delos.
_NON_STANDARD_HMF = pytest.mark.filterwarnings(
    "ignore:^A selection of a mass function other than:UserWarning"
)


@pytest.mark.parametrize(
    "hmf_model",
    [
        "PS",
        "ST",
        pytest.param("REED07", marks=_NON_STANDARD_HMF),
        pytest.param("YUNG24", marks=_NON_STANDARD_HMF),
    ],
)
@pytest.mark.parametrize(
    "ps_model", ["EH", "BBKS", "EFSTATHIOU", "PEEBLES", "WHITE", "CLASS"]
)
def test_hmf_runs(default_input_struct, hmf_model, ps_model):
    mass_range = np.logspace(7, 12, num=64)
    redshift = 8.0

    inputs = default_input_struct.evolve_input_structs(
        POWER_SPECTRUM=ps_model,
        HMF=hmf_model,
    )

    hmf_vals = cf.return_uhmf_value(
        inputs=inputs,
        redshift=redshift,
        mass_values=mass_range,
    )

    assert hmf_vals.shape == (len(mass_range),)
    assert np.all(~np.isnan(hmf_vals))


@_NON_STANDARD_HMF
@pytest.mark.parametrize("hmf_model", ["REED07", "YUNG24"])
@pytest.mark.parametrize("ps_model", ["EH", "BBKS"])
def test_new_hmf_matches_reference(default_input_struct, hmf_model, ps_model):
    redshift = 8.0
    transfer_map = {
        "EH": "EH_NoBAO",
        "BBKS": "BBKS",
    }
    if ps_model == "BBKS":
        transfer_params = {
            "use_sugiyama_baryons": True,
            "use_liddle_baryons": False,
        }
    else:
        transfer_params = {}

    hmf_model_map = {"REED07": "Reed07", "YUNG24": "Yung24"}
    hmf_params_map = {"REED07": {}, "YUNG24": {"units": "physical"}}

    comparison_mf = MassFunction(
        z=redshift,
        Mmin=7,
        Mmax=12,
        hmf_model=hmf_model_map[hmf_model],
        hmf_params=hmf_params_map[hmf_model],
        transfer_model=transfer_map[ps_model],
        transfer_params=transfer_params,
        growth_model="GenMFGrowth",
        delta_c=1.686,
    )
    inputs = default_input_struct.clone(
        cosmo_params=p21c.CosmoParams.from_astropy(
            comparison_mf.cosmo,
            SIGMA_8=comparison_mf.sigma_8,
            POWER_INDEX=comparison_mf.n,
        ),
    ).evolve_input_structs(
        POWER_SPECTRUM=ps_model,
        HMF=hmf_model,
        USE_INTERPOLATION_TABLES="no-interpolation",
    )
    h = inputs.cosmo_params.cosmo.h
    masses = comparison_mf.m / h
    hmf_vals = cf.return_uhmf_value(
        inputs=inputs,
        redshift=redshift,
        mass_values=masses,
    )
    mass_dens = (
        inputs.cosmo_params.cosmo.critical_density(0).to("M_sun Mpc^-3").value
        * inputs.cosmo_params.cosmo.Om0
    )

    np.testing.assert_allclose(
        mass_dens * hmf_vals,
        comparison_mf.dndlnm * (h**3),
        rtol=2e-2,
    )


@pytest.mark.parametrize("hmf_model", ["PS", "ST"])
@pytest.mark.parametrize(
    "ps_model", ["EH", "BBKS", "EFSTATHIOU", "PEEBLES", "WHITE", "CLASS"]
)
def test_chmf_runs(default_input_struct, hmf_model, ps_model):
    delta_range = np.linspace(-1.0, 1.7, num=32)
    condmass_range = np.logspace(8, 13, num=16)
    mass_range = np.logspace(7, 12, num=64)
    redshift = 8.0

    inputs = default_input_struct.evolve_input_structs(
        POWER_SPECTRUM=ps_model,
        HMF=hmf_model,
    )

    hmf_vals = cf.return_chmf_value(
        inputs=inputs,
        redshift=redshift,
        mass_values=mass_range,
        delta_values=delta_range,
        condmass_values=condmass_range,
    )

    assert hmf_vals.shape == (len(delta_range), len(condmass_range), len(mass_range))
    assert np.all(~np.isnan(hmf_vals))


def test_ps_runs(default_input_struct):
    k_values = np.logspace(-3, 1, num=64)

    ps = cf.get_matter_power_values(
        inputs=default_input_struct,
        k_values=k_values,
    )

    assert ps.shape == (len(k_values),)
    assert np.all(ps >= 0.0)

    with pytest.raises(
        ValueError,
        match=r"inputs.matter_options.V_CB_MODEL must be 'FLUCTS' in order to compute the v_cb power spectrum\.",
    ):
        cf.get_vcb_power_values(
            inputs=default_input_struct,
            k_values=k_values,
        )

    ps = cf.get_vcb_power_values(
        inputs=default_input_struct.with_logspaced_redshifts().evolve_input_structs(
            POWER_SPECTRUM="CLASS",
            V_CB_MODEL="FLUCTS",
            K_MAX_FOR_CLASS=1.0,
            USE_MCGS=True,
            USE_TS_FLUCT=True,
            RECOMB_MODEL="inhomogeneous",
            R_BUBBLE_MAX=50.0,
            M_TURN_STELLAR_FEEDBACK=5.0,
        ),
        k_values=k_values,
    )

    assert ps.shape == (len(k_values),)
    assert np.all(ps >= 0.0)


def test_ps_with_A_s_and_sigma8(default_input_struct):
    """Test that we get the same power spectrum, regadless if we use A_s or sigma_8."""
    k_values = np.logspace(-3, 1, num=64)

    input_CLASS = default_input_struct.evolve_input_structs(
        POWER_SPECTRUM="CLASS", K_MAX_FOR_CLASS=1.0
    )
    A_s = input_CLASS.cosmo_params.A_s

    ps_sigma8 = cf.get_matter_power_values(
        inputs=input_CLASS,
        k_values=k_values,
    )
    ps_A_s = cf.get_matter_power_values(
        inputs=input_CLASS.evolve_input_structs(A_s=A_s, SIGMA_8=None),
        k_values=k_values,
    )
    np.testing.assert_allclose(
        ps_sigma8,
        ps_A_s,
        rtol=5e-4,
    )


def make_matterfield_comparison_plot(
    x,
    k,
    true,
    test,
    plt,
    **kwargs,
):
    _fig, axs = plt.subplots(nrows=2, ncols=4, figsize=(16, 8))

    for i, row in enumerate(axs):
        for j, ax in enumerate(row):
            ax.set_xscale("log")
            ax.grid()
            if i == 1:
                ax.set_xlabel("Mass") if j < 2 else ax.set_xlabel("k")
                ax.set_ylim(-1, 1)
                ax.axhline(0, color="k", linestyle="--")
            else:
                ax.set_yscale("log")

            if j == 0:
                ax.set_ylabel("dndlnM")
            elif j == 1:
                ax.set_ylabel("Sigma")
            elif j == 2:
                ax.set_ylabel("dSigmadM")
            else:
                ax.set_ylabel("Power Spectrum")

    axs[0, 0].loglog(x, true[0], linestyle="-", label="Truth", **kwargs)
    axs[0, 0].loglog(x, test[0], linestyle=":", linewidth=3, label="Test", **kwargs)
    axs[1, 0].semilogx(x, (test[0] - true[0]) / true[0], **kwargs)
    axs[0, 0].legend()
    axs[0, 0].set_ylim(1e-12, 1e2)

    axs[0, 1].loglog(x, true[1], linestyle="-", label="Truth", **kwargs)
    axs[0, 1].loglog(x, test[1], linestyle=":", linewidth=3, label="Test", **kwargs)
    axs[1, 1].semilogx(x, (test[1] - true[1]) / true[1], **kwargs)

    axs[0, 2].loglog(x, true[2], linestyle="-", label="Truth", **kwargs)
    axs[0, 2].loglog(x, test[2], linestyle=":", linewidth=3, label="Test", **kwargs)
    axs[1, 2].semilogx(x, (test[2] - true[2]) / true[2], **kwargs)

    axs[0, 3].loglog(k, true[3], linestyle="-", label="Truth", **kwargs)
    axs[0, 3].loglog(k, test[3], linestyle=":", linewidth=3, label="Test", **kwargs)
    axs[1, 3].semilogx(k, (test[3] - true[3]) / true[3], **kwargs)


@pytest.mark.parametrize("what_to_use", ["lightcone", "global_evolution", "nothing"])
@pytest.mark.parametrize("use_mcgs", [True, False])
@pytest.mark.parametrize(
    "func",
    [
        cf.evaluate_SFRD_z,
        cf.evaluate_Nion_z,
        cf.evaluate_SFRD_cond,
        cf.evaluate_Nion_cond,
        cf.evaluate_Xray_cond,
    ],
)
def test_functions_with_and_without_lightcone(
    default_input_struct_lc,
    default_input_struct_lc_mcgs,
    lc,
    default_global_evolution,
    what_to_use,
    use_mcgs,
    func: Callable,
):
    """
    Test that we can run functions with and without a lightcone as an input.

    NOTE: The used inputs and lightcone.inputs are actually not the same when using mcgs!
          But it should not concern us for this test :)
    """
    inputs = default_input_struct_lc_mcgs if use_mcgs else default_input_struct_lc
    lightcone = lc if what_to_use == "lightcone" else None
    global_evolution = (
        default_global_evolution if what_to_use == "global_evolution" else None
    )

    redshifts = [7, 8, 9]
    densities = np.linspace(-0.98, 1.7, num=800)
    radius = 5  # Mpc

    kwargs = {
        cf.evaluate_SFRD_z: {"redshifts": redshifts},
        cf.evaluate_Nion_z: {"redshifts": redshifts},
        cf.evaluate_SFRD_cond: {
            "redshift": redshifts[0],
            "radius": radius,
            "densities": densities,
        },
        cf.evaluate_Nion_cond: {
            "redshift": redshifts[0],
            "radius": radius,
            "densities": densities,
        },
        cf.evaluate_Xray_cond: {
            "redshift": redshifts[0],
            "radius": radius,
            "densities": densities,
        },
    }

    output = func(
        inputs=inputs,
        **kwargs[func],
        lightcone=lightcone,
        global_evolution=global_evolution,
    )
    if func in [cf.evaluate_SFRD_z, cf.evaluate_Nion_z]:
        assert len(output[0]) == len(redshifts)
        if use_mcgs:
            assert len(output[1]) == len(redshifts)
        else:
            assert output[1] is None  # output_mcg should be None if not using mcgs
    elif func in [cf.evaluate_SFRD_cond, cf.evaluate_Nion_cond]:
        assert len(output[0]) == len(densities)
        if use_mcgs:
            assert len(output[1]) == len(densities)
        else:
            assert output[1] is None  # output_mcg should be None if not using mcgs
    elif func == cf.evaluate_Xray_cond:
        assert len(output) == len(densities)


def test_nested_global_evolution_does_not_corrupt_the_backend(
    default_input_struct_lc_mcgs, default_global_evolution
):
    """Computing the global evolution internally must give the same answer as passing it in.

    ``evaluate_Nion_z`` runs a global evolution when it isn't given one, and that runs
    with one-cell inputs of its own. The backend has to be set up for the function's own
    inputs again by the time it calls into C, or the two paths disagree.
    """
    redshifts = [7, 8, 9]

    nion_given, nion_mcg_given = cf.evaluate_Nion_z(
        inputs=default_input_struct_lc_mcgs,
        redshifts=redshifts,
        global_evolution=default_global_evolution,
    )
    nion_internal, nion_mcg_internal = cf.evaluate_Nion_z(
        inputs=default_input_struct_lc_mcgs,
        redshifts=redshifts,
    )

    np.testing.assert_allclose(nion_internal, nion_given, rtol=1e-10)
    np.testing.assert_allclose(nion_mcg_internal, nion_mcg_given, rtol=1e-10)


def test_removed_log10mturns_argument(default_input_struct):
    """Test that removed `log10mturns` arguments raise a TypeError with a message."""
    with pytest.raises(
        TypeError, match="`mturnovers` and `mturnovers_mini` have been removed"
    ):
        cf.compute_luminosity_function(
            inputs=default_input_struct,
            redshifts=[7, 8, 9],
            nbins=100,
            mturnovers=np.array([1e7, 1e8, 1e9]),
            mturnovers_mini=np.array([1e4, 1e5, 1e6]),
        )

    with pytest.raises(TypeError, match="`log10mturns` has been removed"):
        cf.evaluate_SFRD_z(
            inputs=default_input_struct,
            redshifts=[7, 8, 9],
            log10mturns=np.array([8.0, 8.5, 9.0]),
        )

    with pytest.raises(TypeError, match="`log10mturns` has been removed"):
        cf.evaluate_Nion_z(
            inputs=default_input_struct,
            redshifts=[7, 8, 9],
            log10mturns=np.array([8.0, 8.5, 9.0]),
        )

    with pytest.raises(TypeError, match="`log10mturns` has been removed"):
        cf.evaluate_SFRD_cond(
            inputs=default_input_struct,
            redshift=8.0,
            radius=5,
            densities=np.linspace(-0.98, 1.7, num=800),
            log10mturns=np.linspace(8.0, 9.0, num=800),
        )

    with pytest.raises(
        TypeError, match="`l10mturns_acg` and `l10mturns_mcg` have been removed"
    ):
        cf.evaluate_Nion_cond(
            inputs=default_input_struct,
            redshift=8.0,
            radius=5,
            densities=np.linspace(-0.98, 1.7, num=800),
            l10mturns_acg=np.linspace(8.0, 9.0, num=800),
            l10mturns_mcg=np.linspace(7.0, 8.0, num=800),
        )

    with pytest.raises(TypeError, match="`log10mturns` has been removed"):
        cf.evaluate_Xray_cond(
            inputs=default_input_struct,
            redshift=8.0,
            radius=5,
            densities=np.linspace(-0.98, 1.7, num=800),
            log10mturns=np.linspace(8.0, 9.0, num=800),
        )


def test_removed_arguments_are_cleaned_up_in_v5():
    """Reminder to remove the TypeError checks for log10mturns etc. in v5."""
    version = tuple(int(x) for x in p21c.__version__.split(".")[:2])
    if version >= (5, 0):
        pytest.fail(
            "Version is now >= 5.0 — please remove the deprecated `mturnovers`, "
            "`log10mturns`, `l10mturns_acg`, and `l10mturns_mcg` arguments and this test."
        )


@pytest.mark.parametrize("use_mcgs", [True, False])
@pytest.mark.parametrize("use_reionization_photoheating_feedback", [True, False])
@pytest.mark.parametrize("log10_m_turn_stellar_feedback", [5.0, 6.0, 7.0, 8.0, 9.0])
def test_compute_mturns_model(
    default_input_struct_ts,
    use_mcgs,
    log10_m_turn_stellar_feedback,
    use_reionization_photoheating_feedback,
):
    """
    Test that the the turnover masses follow our model.

    Our model is that the turnover mass is the maximum of three mass scales:
    1. The atomic (molecular) cooling mass scale for ACGs (MCGs)
    2. The stellar feedback mass scale
    3. The reionization feedback mass scale (if applicable)

    If we make a change in the turnover mass model in the C code, this test should fail and we should update it to reflect the new model.
    """
    if not use_mcgs and use_reionization_photoheating_feedback:
        pytest.skip(
            "NO POINT IN TESTING REIONIZATION FEEDBACK ON MCG TURNOVER MASS WITHOUT MCGS"
        )

    nz = 20
    redshifts = np.linspace(5, 35, num=nz)
    # Draw fields from a uniform distribution to test the function.
    # The actual values don't matter, as long as they are within the expected range
    rng = np.random.default_rng(1337)
    J_LW_21 = rng.uniform(low=0, high=10, size=nz)
    v_cb = rng.uniform(low=0, high=50, size=nz)
    ionisation_rate_G12 = rng.uniform(low=0, high=10, size=nz)
    # z_reion must be greater than the current redshift
    z_reion = np.maximum(redshifts, rng.uniform(low=5, high=10, size=nz))

    # The sweep includes feedback > 8, which warns when MCGs are enabled.
    feedback_warning = (
        pytest.warns(
            UserWarning,
            match=r"^You are setting M_TURN_STELLAR_FEEDBACK > 8",
        )
        if use_mcgs and log10_m_turn_stellar_feedback > 8
        else nullcontext()
    )

    with feedback_warning:
        inputs = default_input_struct_ts.evolve_input_structs(
            RECOMB_MODEL="inhomogeneous",
            R_BUBBLE_MAX=50.0,
            M_TURN_STELLAR_FEEDBACK=log10_m_turn_stellar_feedback,
            USE_MCGS=use_mcgs,
            V_CB_MODEL="AVG-DEBUG" if use_mcgs else "NONE",
            USE_REIONIZATION_PHOTOHEATING_FEEDBACK=(
                use_reionization_photoheating_feedback
            ),
        )
    # Compute the turnover masses from the C code, these are the values under test
    # NOTE: to save time, the C code actually computes the inhomogeneous turnover masses at every cell,
    #       while the homogeneous ACG turnover mass is computed outside the box loop.
    #       The function below already includes the homogeneous ACG turnover mass in its calculation
    Mturn_acg_test, M_turn_mcg_test = cf.compute_mturns(
        inputs=inputs,
        redshifts=redshifts,
        J_LW_21=J_LW_21,
        v_cb=v_cb,
        ionisation_rate_G12=ionisation_rate_G12,
        z_reion=z_reion,
    )
    # Compute the "standard" turnover masses for ACGs and MCGs
    M_turn_acg = cf.get_atomic_cooling_mass_threshold(
        inputs=inputs,
        redshifts=redshifts,
    )
    M_turn_mcg = cf.get_molecular_cooling_threshold_with_feedbacks(
        inputs=inputs,
        redshifts=redshifts,
        J_LW_21=J_LW_21,
        v_cb=v_cb,
    )
    # Compute the reionization feedback turnover mass, if applicable
    if use_reionization_photoheating_feedback:
        M_turn_r = cf.get_reionization_feedback_mass(
            inputs=inputs,
            redshifts=redshifts,
            ionisation_rate_G12=ionisation_rate_G12,
            z_reion=z_reion,
        )

    # Determine the final turnover masses by taking the maximum of three mass scales
    M_turn_acg = np.maximum(M_turn_acg, pow(10.0, log10_m_turn_stellar_feedback))
    if use_reionization_photoheating_feedback:
        M_turn_acg = np.maximum(M_turn_acg, M_turn_r)
    if use_mcgs:
        M_turn_mcg = np.maximum(M_turn_mcg, pow(10.0, log10_m_turn_stellar_feedback))
        if use_reionization_photoheating_feedback:
            M_turn_mcg = np.maximum(M_turn_mcg, M_turn_r)

    # Compare the results
    np.testing.assert_allclose(Mturn_acg_test, M_turn_acg, rtol=1e-4)
    if use_mcgs:
        np.testing.assert_allclose(M_turn_mcg_test, M_turn_mcg, rtol=1e-4)


@pytest.mark.parametrize("v_cb_model", ["NONE", "AVG-AUTO", "FLUCTS", "AVG-DEBUG"])
def test_roundtrip_mturns(default_input_struct_ts, v_cb_model):
    """Test that the mturns computed in the global evolution can be used to compute the same mturns through the compute_mturns function."""
    inputs = default_input_struct_ts.evolve_input_structs(
        USE_MCGS=v_cb_model != "NONE",
        RECOMB_MODEL="inhomogeneous",
        R_BUBBLE_MAX=50.0,
        K_MAX_FOR_CLASS=1.0,
        V_CB_MODEL=v_cb_model,
        M_TURN_STELLAR_FEEDBACK=8.0 if v_cb_model == "NONE" else 5.0,
        POWER_SPECTRUM="CLASS" if v_cb_model == "FLUCTS" else "EH",
    )
    # Run global evolution and extract global fields
    global_evolution = p21c.run_global_evolution(inputs=inputs)
    log10_mturn_acg_global = global_evolution.quantities["log10_mturn_acg"]
    log10_mturn_mcg_global = global_evolution.quantities["log10_mturn_mcg"]
    # Without MCGs there is no Lyman-Werner feedback, so no J_21_LW field.
    J_21_LW_global = (
        global_evolution.quantities["J_21_LW"]
        if inputs.astro_options.USE_MCGS
        else np.zeros_like(global_evolution.node_redshifts)
    )
    z_reion_global = global_evolution.quantities["z_reion"]
    ionisation_rate_G12_global = global_evolution.quantities["ionisation_rate_G12"]
    # Global v_cb is determined according to V_CB_MODEL
    match inputs.matter_options.V_CB_MODEL:
        case "NONE":
            v_cb = 0.0
        case "AVG-AUTO" | "FLUCTS":
            v_cb = inputs.cosmo_tables.V_CB_AVG
        case "AVG-DEBUG":
            v_cb = inputs.astro_params.V_CB_AVG_DEBUG

    # Given the above fields, compute mturns using the cfuncs function
    Mturn_acg_global, M_turn_mcg_global = cf.compute_mturns(
        inputs=inputs,
        redshifts=global_evolution.node_redshifts,
        J_LW_21=J_21_LW_global,
        v_cb=np.full_like(global_evolution.node_redshifts, v_cb),
        ionisation_rate_G12=ionisation_rate_G12_global,
        z_reion=z_reion_global,
    )
    # And compare!
    np.testing.assert_allclose(
        log10_mturn_acg_global,
        np.log10(Mturn_acg_global),
        rtol=1e-4,
    )
    if inputs.astro_options.USE_MCGS:
        np.testing.assert_allclose(
            log10_mturn_mcg_global,
            np.log10(M_turn_mcg_global),
            rtol=1e-4,
        )


@pytest.mark.parametrize("hmf", ["PS", "ST"])
def test_xray_emissivity_of_collapsed_cells(default_input_struct_ts, hmf):
    """The X-ray emissivity is continuous where the density exceeds the barrier."""
    inputs = default_input_struct_ts.evolve_input_structs(USE_METALLICITY=True, HMF=hmf)
    # just below and above 0.99 delta_crit for PS; ST has a lower barrier
    densities = np.array([1.5, 1.6, 1.8, 3.0])
    kw = {"inputs": inputs, "redshift": 7.0, "radius": 1.25, "densities": densities}
    xray = cf.evaluate_Xray_cond(**kw)
    sfrd = cf.evaluate_SFRD_cond(**kw)[0]
    assert np.all(xray > 0)
    assert np.all(sfrd > 0)
    ratio = xray / sfrd
    np.testing.assert_allclose(ratio, ratio[0], rtol=0.2)


@pytest.mark.parametrize("func", [cf.evaluate_SFRD_z, cf.evaluate_Nion_z])
def test_mcg_history_independent_of_redshift_order(default_input_struct_lc, func):
    """The MCG contribution must not depend on the order of the redshifts."""
    inputs = default_input_struct_lc.evolve_input_structs(
        USE_MCGS=True,
        V_CB_MODEL="AVG-DEBUG",
        RECOMB_MODEL="inhomogeneous",
        R_BUBBLE_MAX=50.0,
        USE_TS_FLUCT=True,
        USE_REIONIZATION_PHOTOHEATING_FEEDBACK=False,
        M_TURN_STELLAR_FEEDBACK=5.0,
    ).with_logspaced_redshifts(zmin=6, step=1.2)
    z = np.array([8.0, 12.0, 16.0])
    kw = {"inputs": inputs, "global_evolution": p21c.run_global_evolution(inputs)}
    up = func(redshifts=z, **kw)[1]
    down = func(redshifts=z[::-1], **kw)[1]
    assert np.all(up > 0)
    np.testing.assert_allclose(up, down[::-1], rtol=1e-2)


def test_peebles_transfer_function(default_input_struct):
    """The PEEBLES matter power spectrum follows the analytic Peebles transfer function."""
    k = np.array([0.1, 1.0, 10.0])
    inputs = default_input_struct.evolve_input_structs(POWER_SPECTRUM="PEEBLES")
    peebles = cf.get_matter_power_values(inputs=inputs, k_values=k)
    cp = inputs.cosmo_params
    gamma = cp.OMm * cp.hlittle * np.exp(-cp.OMb - cp.OMb / cp.OMm)
    aa = 8.0 / (cp.hlittle * gamma)
    bb = 4.7 / (cp.hlittle * gamma) ** 2
    t_peebles = 1.0 / (1.0 + aa * k + bb * k**2)
    expected_ratio = (k / k[0]) ** cp.POWER_INDEX * (t_peebles / t_peebles[0]) ** 2
    assert np.all(peebles > 0)
    np.testing.assert_allclose(peebles / peebles[0], expected_ratio, rtol=1e-5)


@pytest.mark.parametrize("filt", ["spherical-tophat", "gaussian"])
def test_sigma_derivative_is_consistent(default_input_struct, filt):
    """dsigma^2/dM must be the derivative of sigma^2, for both filters."""
    inputs = default_input_struct.evolve_input_structs(
        FILTER=filt, USE_INTERPOLATION_TABLES="no-interpolation"
    )
    m = np.logspace(9, 14, 6)
    eps = 1e-3
    _, dsigmasq = cf.evaluate_sigma(inputs=inputs, masses=m)
    hi, _ = cf.evaluate_sigma(inputs=inputs, masses=m * (1 + eps))
    lo, _ = cf.evaluate_sigma(inputs=inputs, masses=m * (1 - eps))
    np.testing.assert_allclose(dsigmasq, (hi**2 - lo**2) / (2 * eps * m), rtol=1e-3)


def test_gaussian_filter_sigma8_normalisation(default_input_struct):
    """SIGMA_8 normalisation must use the top-hat window even when FILTER='gaussian'."""
    k = np.logspace(-4, 2, 200)
    pk_tophat = cf.get_matter_power_values(
        inputs=default_input_struct.evolve_input_structs(FILTER="spherical-tophat"),
        k_values=k,
    )
    pk_gauss = cf.get_matter_power_values(
        inputs=default_input_struct.evolve_input_structs(FILTER="gaussian"),
        k_values=k,
    )
    np.testing.assert_allclose(pk_gauss, pk_tophat, rtol=1e-5)
