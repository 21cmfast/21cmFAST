"""Test the GlobalEvolution class."""

import numpy as np
import pytest

import py21cmfast as p21c
from py21cmfast import GlobalEvolution

# CONST-ION-EFF uses the EPS conditional mass function with the default HMF.
_SOURCE_MODELS = [
    pytest.param(
        "CONST-ION-EFF",
        marks=pytest.mark.filterwarnings(
            "ignore:^Your model .*uses the EPS conditional mass function:UserWarning"
        ),
    ),
    "E-INTEGRAL",
    "L-INTEGRAL",
]


@pytest.mark.parametrize("source_model", _SOURCE_MODELS)
def test_global_quantities(default_input_struct_ts, source_model):
    """Test that global quantities behave as expected."""
    global_evolution = p21c.run_global_evolution(
        inputs=default_input_struct_ts.with_logspaced_redshifts(),
        source_model=source_model,
    )

    z = np.array(global_evolution.node_redshifts)
    T_gamma = 2.7255 * (1.0 + z)
    T_k = global_evolution.quantities["kinetic_temp_neutral"]
    T_s = global_evolution.quantities["spin_temperature"]
    x_HI = global_evolution.quantities["neutral_fraction"]
    T_21 = global_evolution.quantities["brightness_temp"]

    # Find where the minimum temperature is
    min_idx_Tk = np.argmin(T_k)
    min_idx_Ts = np.argmin(T_s)
    # Check it's not at the edges (i.e., there's a true minimum)
    assert 0 < min_idx_Tk < len(T_k) - 1
    assert 0 < min_idx_Ts < len(T_s) - 1
    # Test that the gas is cooled down (by adiabatic cooling) before it is heated up (by X-rays)
    # NOTE: we don't check that the spin temperature continues to climb after the minimum,
    #       because the Lya coupling could decrease at some point, thus lowering the spin temperature
    assert np.all(np.diff(T_k[: min_idx_Tk + 1]) <= 0)
    assert np.all(np.diff(T_k[min_idx_Tk:]) >= 0)
    assert np.all(np.diff(T_s[: min_idx_Ts + 1]) <= 0)

    # Check that the spin temperature is contained between the gas temperature and the CMB temperature
    assert np.all(T_s <= np.maximum(T_gamma, T_k))
    assert np.all(np.minimum(T_gamma, T_k) <= T_s)

    # Make sure that the x_HI curve is montonotonously decreasing
    assert np.all(np.diff(x_HI) <= 0)

    # Test that global signal has two local maxima and minima
    sign_changes = np.diff(np.sign(np.diff(T_21)))
    local_maxima_indices = np.where(sign_changes < 0)[0]
    local_minima_indices = np.where(sign_changes > 0)[0]
    assert len(local_maxima_indices) == 2  # Lya coupling + reionization start
    assert len(local_minima_indices) == 2  # X-ray heating + reionization end

    # Check that the brightness temperature vanishes when reionization ended
    assert np.all(T_21[local_minima_indices[1] + 1 :] == 0.0)
    assert np.all(x_HI[local_minima_indices[1] + 1 :] == 0.0)


@pytest.mark.parametrize("source_model", _SOURCE_MODELS)
def test_run_global_evolution_without_source_model(
    default_input_struct_ts, source_model
):
    """Test that run_global_evolution works without specifying source_model."""
    global_evolution = p21c.run_global_evolution(
        inputs=default_input_struct_ts.evolve_input_structs(SOURCE_MODEL=source_model)
    )
    assert isinstance(global_evolution, GlobalEvolution)


def test_run_global_evolution_without_Ts(default_input_struct):
    """Test global evolution with spin-temperature fluctuations disabled."""
    inputs = default_input_struct.with_logspaced_redshifts().evolve_input_structs(
        USE_TS_FLUCT=False, NON_CUBIC_FACTOR=1
    )
    with pytest.warns(
        UserWarning, match=r"^Your inputs\.astro_options\.USE_TS_FLUCT = False"
    ):
        global_evolution = p21c.run_global_evolution(inputs=inputs)
    assert isinstance(global_evolution, GlobalEvolution)
    assert global_evolution.quantities["neutral_fraction"].size > 0


def test_run_global_evolution_with_more_than_one_cell(
    default_input_struct_ts: p21c.InputParameters,
):
    """Normalize spatial input dimensions to one cell before global evolution."""
    inputs = default_input_struct_ts.with_logspaced_redshifts(
        zmin=30
    ).evolve_input_structs(HII_DIM=2, DIM=4, NON_CUBIC_FACTOR=2)
    global_evolution = p21c.run_global_evolution(inputs=inputs)

    simulation = global_evolution.inputs.simulation_options
    assert simulation.HII_DIM == 1
    assert simulation.DIM == 1
    assert simulation.NON_CUBIC_FACTOR == 1
    assert global_evolution.quantities["neutral_fraction"].size > 0


def test_run_global_evolution_from_template():
    """Test that run_global_evolution doesn't crash when using a template."""
    global_evolution = p21c.run_global_evolution(
        inputs=p21c.InputParameters.from_template("latest", random_seed=1234)
    )
    assert isinstance(global_evolution, GlobalEvolution)


def test_global_evolution_roundtrip(test_direc, default_input_struct_ts):
    """Test that the save/from_file methods yield the same GlobalEvolution object."""
    global_evolution1 = p21c.run_global_evolution(inputs=default_input_struct_ts)
    fname = test_direc / "global_evolution.h5"
    global_evolution1.save(path=fname)
    global_evolution2 = GlobalEvolution.from_file(fname)

    assert global_evolution1 == global_evolution2


@pytest.mark.parametrize("source_model", ["X-INTEGRAL", "DEXM-ESF", "CHMF-SAMPLER"])
def test_global_evolution_bad_inputs(default_input_struct_ts, source_model):
    """Test run_global_evolution with bad inputs."""
    with pytest.raises(ValueError, match="'source_model' must be one of"):
        p21c.run_global_evolution(
            inputs=default_input_struct_ts, source_model=source_model
        )
    if source_model == "X-INTEGRAL":
        pytest.xfail("X-INTEGRAL is not a valid option for SOURCE_MODEL.")
    else:
        with pytest.raises(
            ValueError,
            match="You did not specify 'source_model', but SOURCE_MODEL in `inputs` has discrete halos!",
        ):
            p21c.run_global_evolution(
                inputs=default_input_struct_ts.evolve_input_structs(
                    SOURCE_MODEL=source_model
                ),
            )


def test_linear_perturbation_theory(default_input_struct_ts):
    """
    Test that we can do linear perturbation theory with 21cmFAST.

    What this test does is to confirm that the contrast of the fields we compute does not depend
    on our chosen initial perturbation, at first order.
    """
    delta1 = 1e-7
    delta2 = 1e-8

    # Compute global evolution three times.
    # We stop at relatively high redshift, where linear perturbation theory becomes non-valid below it
    inputs = default_input_struct_ts.with_logspaced_redshifts(zmin=20)
    global_evolution_0 = p21c.run_global_evolution(inputs=inputs)
    global_evolution_delta1 = p21c.run_global_evolution(
        inputs=inputs, overdensity_z0=delta1
    )
    global_evolution_delta2 = p21c.run_global_evolution(
        inputs=inputs, overdensity_z0=delta2
    )

    for quantity in global_evolution_0.quantities:
        f_0 = global_evolution_0.quantities[quantity]

        f_delta1 = global_evolution_delta1.quantities[quantity]
        contrast1 = (f_delta1 - f_0) / delta1

        f_delta2 = global_evolution_delta2.quantities[quantity]
        contrast2 = (f_delta2 - f_0) / delta2

        np.testing.assert_allclose(contrast1, contrast2, atol=0, rtol=1e-5)


# The default inputs don't evolve the spin temperature, which warns; only density matters here.
@pytest.mark.filterwarnings(
    r"ignore:^Your inputs\.astro_options\.USE_TS_FLUCT = False:UserWarning"
)
def test_linear_density_field(default_input_struct):
    """Test that the linear density field grows linearly with time."""
    delta1 = 1e-7
    delta2 = 1e-8

    global_evolution1 = p21c.run_global_evolution(
        inputs=default_input_struct, overdensity_z0=delta1
    )
    global_evolution2 = p21c.run_global_evolution(
        inputs=default_input_struct, overdensity_z0=delta2
    )

    growth_factor1 = global_evolution1.quantities["density"] / delta1
    growth_factor2 = global_evolution2.quantities["density"] / delta2

    # Test that the linear density field is linear
    np.testing.assert_allclose(growth_factor1, growth_factor2, atol=0, rtol=1e-5)

    # Test that the linear density field grows with time
    assert np.all(np.diff(growth_factor1) < 0)
