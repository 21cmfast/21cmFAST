"""
Tests of single-field low-level functions.

These are designed to be unit-tests of the wrapper functionality. They do not test for
correctness of simulations, but whether different parameter options work/don't work as
intended.
"""

import numpy as np
import pytest

import py21cmfast as p21c
from py21cmfast import (
    BrightnessTemp,
    EmissivityFields,
    HaloCatalog,
    InitialConditions,
    IonizedBox,
    OutputCache,
    PerturbedField,
    TsBox,
)
from py21cmfast.drivers.single_field import setup_radiation_fields
from py21cmfast.wrapper.arrays import Array


@pytest.fixture(scope="module")
def ic_newseed(default_input_struct, cache: p21c.OutputCache):
    return p21c.compute_initial_conditions(
        inputs=default_input_struct.clone(random_seed=33), write=True, cache=cache
    )


@pytest.fixture(scope="module")
def ic_with_halos(default_input_struct, cache: p21c.OutputCache):
    return p21c.compute_initial_conditions(
        inputs=default_input_struct.evolve_input_structs(SOURCE_MODEL="CHMF-SAMPLER"),
        write=True,
        cache=cache,
    )


@pytest.fixture(scope="module")
def perturb_field_lowz(ic: InitialConditions, low_redshift: float, cache: OutputCache):
    """A default perturb_field."""
    return p21c.perturb_field(
        redshift=low_redshift,
        initial_conditions=ic,
        write=True,
        cache=cache,
    )


@pytest.fixture(scope="module")
def ionize_box_lowz(
    ic: InitialConditions,
    perturb_field_lowz: p21c.PerturbedField,
    cache: OutputCache,
):
    """A default ionize_box at lower redshift."""
    return p21c.compute_ionization_field(
        initial_conditions=ic,
        perturbed_field=perturb_field_lowz,
        write=True,
        cache=cache,
    )


@pytest.fixture(scope="module")
def spin_temp_evolution(ic: InitialConditions, default_input_struct_ts: TsBox, cache):
    """An example spin temperature evolution."""
    scrollz = default_input_struct_ts.node_redshifts
    st_prev = None
    outputs = []
    for z in scrollz:
        pt = p21c.perturb_field(
            redshift=z,
            initial_conditions=ic,
            inputs=default_input_struct_ts,
            cache=cache,
        )
        emissivity_fields = p21c.compute_emissivity_fields(
            redshift=z,
            initial_conditions=ic,
            perturbed_field=pt,
            inputs=default_input_struct_ts,
            cache=cache,
        )

        rf = p21c.compute_radiation_fields(
            emissivity_fields_list=[emissivity_fields],
            redshift=z,
            cache=cache,
        )

        st = p21c.compute_spin_temperature(
            initial_conditions=ic,
            perturbed_field=pt,
            previous_spin_temp=st_prev,
            radiation_fields=rf,
            inputs=default_input_struct_ts,
            cache=cache,
        )
        outputs.append(
            {
                "redshift": z,
                "perturbed_field": pt,
                "emissivity_fields": emissivity_fields,
                "radiation_fields": rf,
                "spin_temp": st,
            }
        )
        st_prev = st

    return outputs


def test_pf_unnamed_param():
    """Try using an un-named parameter."""
    with pytest.raises(TypeError):
        p21c.perturb_field(7)


def test_perturb_field_ic(perturbed_field, ic):
    # this will run perturb_field again,
    # it should produce exactly the same as the default perturb_field since it has
    # the same seed.
    pf = p21c.perturb_field(
        redshift=perturbed_field.redshift,
        initial_conditions=ic,
        regenerate=True,
    )

    assert pf.density.shape == ic.lowres_density.shape
    assert pf.cosmo_params == ic.cosmo_params
    assert pf.simulation_options == ic.simulation_options
    assert not np.all(pf.density == 0)

    assert pf.simulation_options == perturbed_field.simulation_options
    assert pf.cosmo_params == perturbed_field.cosmo_params

    assert pf == perturbed_field


def test_new_seeds(
    ic_newseed,
    perturb_field_lowz,
    ionize_box_lowz,
    default_input_struct,
    cache,
):
    # Perturbed Field
    pf = p21c.perturb_field(
        redshift=perturb_field_lowz.redshift, initial_conditions=ic_newseed, cache=cache
    )

    # we didn't write it, and this has a different seed
    assert cache.find_existing(pf) is None
    assert pf.random_seed != perturb_field_lowz.random_seed
    assert not np.all(pf.density == perturb_field_lowz.density)

    # Ionization Box
    with pytest.raises(
        ValueError,
        match="InputParameters in perturbed_field do not match those in initial_conditions",
    ):
        p21c.compute_ionization_field(
            initial_conditions=ic_newseed,
            perturbed_field=perturb_field_lowz,
            cache=cache,
        )

    ib = p21c.compute_ionization_field(
        initial_conditions=ic_newseed, perturbed_field=pf, cache=cache
    )

    # we didn't write it, and this has a different seed
    assert cache.find_existing(ib) is None
    assert ib.random_seed != ionize_box_lowz.random_seed
    assert not np.all(ib.neutral_fraction == ionize_box_lowz.neutral_fraction)


def test_ib_from_pf(perturbed_field, ic, cache):
    ib = p21c.compute_ionization_field(
        initial_conditions=ic, perturbed_field=perturbed_field, cache=cache
    )
    assert ib.redshift == perturbed_field.redshift
    assert ib.inputs == perturbed_field.inputs


def test_ib_bad_st(ic, default_input_struct, perturbed_field, redshift, cache):
    with pytest.raises(TypeError, match="spin_temp should be of type TsBox"):
        p21c.compute_ionization_field(
            inputs=default_input_struct,
            initial_conditions=ic,
            perturbed_field=perturbed_field,
            spin_temp=ic,
            cache=cache,
        )


def test_bt(
    ionize_box, default_input_struct, spin_temp_evolution, perturbed_field, cache
):
    curr_st = spin_temp_evolution[-1]["spin_temp"]

    # this will fail because ionized_box was not created with spin temperature.
    with pytest.raises(
        ValueError,
        match="InputParameters in spin_temp do not match those in ionized_box",
    ):
        p21c.brightness_temperature(
            ionized_box=ionize_box,
            perturbed_field=perturbed_field,
            spin_temp=curr_st,
            cache=cache,
        )

    bt = p21c.brightness_temperature(
        ionized_box=ionize_box, perturbed_field=perturbed_field, cache=cache
    )

    assert bt.inputs == perturbed_field.inputs


def test_coeval_against_direct(
    redshift: float,
    ic: p21c.InitialConditions,
    perturbed_field: p21c.PerturbedField,
    ionize_box: p21c.IonizedBox,
    cache,
):
    [coeval] = p21c.run_coeval(
        out_redshifts=redshift, initial_conditions=ic, cache=cache
    )

    assert coeval.initial_conditions == ic
    assert coeval.perturbed_field == perturbed_field
    assert coeval.ionized_box == ionize_box


def test_parameter_override(
    ic: p21c.InitialConditions,
    default_input_struct: p21c.InputParameters,
    ionize_box: p21c.IonizedBox,
    perturbed_field: p21c.PerturbedField,
):
    """Ensure that we use the correct parameters for all calculations.

    Tests compatible but unequal parameter sets
    """
    inputs_changenodes = default_input_struct.clone(node_redshifts=(12, 10, 8))

    pf = p21c.perturb_field(
        redshift=12.0, initial_conditions=ic, inputs=inputs_changenodes
    )

    assert isinstance(pf, p21c.PerturbedField)
    assert pf.inputs == inputs_changenodes
    assert pf.inputs != ic.inputs
    assert pf != perturbed_field

    inputs_changeastro = inputs_changenodes.evolve_input_structs(F_STAR10_ACG=-3.0)

    ib = p21c.compute_ionization_field(
        initial_conditions=ic,
        perturbed_field=pf,
        inputs=inputs_changeastro,
        write=False,
    )

    assert isinstance(ib, p21c.IonizedBox)
    assert ib.inputs == inputs_changeastro
    assert ib.inputs != pf.inputs
    assert ib != ionize_box


def test_incompatible_parameters(
    ic: p21c.InitialConditions,
    default_input_struct: p21c.InputParameters,
    ionize_box: p21c.IonizedBox,
    perturbed_field: p21c.PerturbedField,
):
    """Ensure that we throw errors when incompatible parameters are given."""
    df_dim = default_input_struct.simulation_options.DIM
    inputs_changedim = default_input_struct.evolve_input_structs(DIM=df_dim + 1)
    with pytest.raises(
        ValueError, match="InputParameters in InitialConditions do not match those in"
    ):
        p21c.perturb_field(
            redshift=10.0, initial_conditions=ic, inputs=inputs_changedim
        )

    inputs_changenodes = default_input_struct.clone(node_redshifts=(12, 10, 8))
    with pytest.raises(
        ValueError, match="InputParameters in PerturbedField do not match those in"
    ):
        p21c.compute_ionization_field(
            initial_conditions=ic,
            perturbed_field=perturbed_field,
            inputs=inputs_changenodes,
            write=False,
        )


@pytest.mark.parametrize("regenerate", [True, False])
def test_halo_catalog_trim(ic_with_halos, cache, regenerate):
    """Test whether the halo catalog is correctly trimmed to the number of halos found."""
    halo_catalog = p21c.determine_halo_catalog(
        redshift=10.0,
        initial_conditions=ic_with_halos,
        write=True,
        cache=cache,
        regenerate=regenerate,
    )

    # Make sure the size of the halo catalog is the same as the number of halos that were found
    assert halo_catalog.buffer_size == halo_catalog.n_halos
    assert halo_catalog.halo_masses.shape == (halo_catalog.n_halos,)
    assert halo_catalog.star_rng.shape == (halo_catalog.n_halos,)
    assert halo_catalog.sfr_rng.shape == (halo_catalog.n_halos,)
    assert halo_catalog.xray_rng.shape == (halo_catalog.n_halos,)
    assert halo_catalog.halo_coords.shape == (halo_catalog.n_halos, 3)


def test_using_cached_halo_catalog(ic_with_halos, test_direc):
    """Test whether the C-based memory in halo fields is cached correctly.

    Prior to v3.1 this was segfaulting, so this test ensure that this behaviour does
    not regress.
    """
    cache = OutputCache(test_direc)

    halo_catalog = p21c.determine_halo_catalog(
        redshift=10.0, initial_conditions=ic_with_halos, write=True, cache=cache
    )

    pt_halos = p21c.perturb_halo_catalog(
        initial_conditions=ic_with_halos,
        halo_catalog=halo_catalog,
        write=True,
        cache=cache,
        regenerate=False,
    )

    # Now get the halo field again at the same redshift -- should be cached
    new_halo_catalog = p21c.determine_halo_catalog(
        redshift=10.0,
        initial_conditions=ic_with_halos,
        write=False,
        regenerate=False,
    )

    new_pt_halos = p21c.perturb_halo_catalog(
        initial_conditions=ic_with_halos,
        halo_catalog=new_halo_catalog,
        write=False,
        regenerate=False,
    )

    np.testing.assert_allclose(new_halo_catalog.halo_masses, halo_catalog.halo_masses)
    np.testing.assert_allclose(pt_halos.halo_coords, new_pt_halos.halo_coords)


def test_incompatible_redshifts(default_input_struct, ic):
    """Test whether bad redshifts are handled correctly."""
    inputs = default_input_struct.clone(node_redshifts=np.array([16.0, 14.0, 12.0]))

    # generate some PetrurbedFields to use
    # NOTE: the checks still happen even if the field is not used due to flags
    ptb_list = [
        p21c.perturb_field(
            initial_conditions=ic, redshift=z, inputs=inputs, write=False
        )
        for z in inputs.node_redshifts
    ]

    kw = {
        "initial_conditions": ic,
        "inputs": inputs,
    }
    # try passing the current redshift == previous
    with pytest.raises(ValueError, match="Incompatible redshifts with inputs"):
        p21c.compute_ionization_field(
            perturbed_field=ptb_list[1],
            previous_perturbed_field=ptb_list[1],
            **kw,
        )

    # try passing the previous redshift < current
    with pytest.raises(ValueError, match="Incompatible redshifts with inputs"):
        p21c.compute_ionization_field(
            perturbed_field=ptb_list[1],
            previous_ionize_box=ptb_list[2],
            **kw,
        )

    # try skipping a step
    with pytest.raises(ValueError, match="Incompatible redshifts with inputs"):
        p21c.compute_ionization_field(
            perturbed_field=ptb_list[2],
            previous_perturbed_field=ptb_list[0],
            **kw,
        )


def test_photoncons_backend_error(redshift, default_input_struct, ic):
    """Test whether the error is raised when you try a photoncons run without proper setup."""
    from py21cmfast.wrapper.photoncons import _photoncons_state

    _photoncons_state.calibration_inputs = None

    inputs = default_input_struct.evolve_input_structs(PHOTON_CONS_TYPE="z-photoncons")

    # first test if the error occurs with no inputs
    with pytest.raises(
        ValueError, match="Photon conservation is needed but not initialised"
    ):
        p21c.perturb_field(redshift=redshift, initial_conditions=ic, inputs=inputs)

    # test if the error occurs with the wrong inputs
    p21c.setup_photon_cons(initial_conditions=ic, inputs=inputs)
    with pytest.raises(
        ValueError, match="Photon conservation is needed but not initialised"
    ):
        p21c.perturb_field(
            redshift=redshift,
            initial_conditions=ic,
            inputs=inputs.evolve_input_structs(PHOTON_CONS_TYPE="f-photoncons"),
        )

    # finally test if the calibration works when set up correctly
    p21c.perturb_field(
        redshift=redshift,
        initial_conditions=ic,
        inputs=inputs,
    )


def test_global_properties(
    default_input_struct, ionize_box, spin_temp_evolution, perturbed_field
):
    """Test the global properties which exist in some OutputStruct subclasses."""
    st_new = TsBox.new(inputs=default_input_struct, redshift=10.0)
    with pytest.raises(AttributeError, match="global_Ts is not defined"):
        _ = st_new.global_Ts

    with pytest.raises(AttributeError, match="global_Tk is not defined"):
        _ = st_new.global_Tk

    with pytest.raises(AttributeError, match="global_x_e is not defined"):
        _ = st_new.global_x_e

    ion_new = IonizedBox.new(inputs=default_input_struct, redshift=10.0)
    with pytest.raises(AttributeError, match="global_xH is not defined"):
        _ = ion_new.global_xH

    bt_new = BrightnessTemp.new(inputs=default_input_struct, redshift=10.0)
    with pytest.raises(AttributeError, match="global_Tb is not defined"):
        _ = bt_new.global_Tb

    curr_st = spin_temp_evolution[-1]["spin_temp"]
    assert curr_st.global_Ts == np.mean(curr_st.get("spin_temperature"))
    assert curr_st.global_Tk == np.mean(curr_st.get("kinetic_temp_neutral"))
    assert curr_st.global_x_e == np.mean(curr_st.get("xray_ionised_fraction"))

    assert ionize_box.global_xH == np.mean(ionize_box.get("neutral_fraction"))

    bt = p21c.brightness_temperature(
        ionized_box=ionize_box, perturbed_field=perturbed_field
    )
    assert bt.global_Tb == np.mean(bt.get("brightness_temp"))


def test_bad_input_structs(default_input_struct_ts, spin_temp_evolution):
    """Test that we raise errors when required input structs are omitted."""
    # setting parameters for the maximum number of fields required
    test_inputs = default_input_struct_ts.evolve_input_structs(
        USE_MCGS=True,
        SOURCE_MODEL="CHMF-SAMPLER",
        RECOMB_MODEL="inhomogeneous",
        R_BUBBLE_MAX=50.0,
        V_CB_MODEL="FLUCTS",
        POWER_SPECTRUM="CLASS",
        K_MAX_FOR_CLASS=1.0,
        M_TURN_STELLAR_FEEDBACK=5.0,
    ).clone(node_redshifts=(35.0, 11.0, 10.0))

    test_inputs_eulerian = test_inputs.evolve_input_structs(
        SOURCE_MODEL="E-INTEGRAL",
        V_CB_MODEL="FLUCTS",
        POWER_SPECTRUM="CLASS",
        K_MAX_FOR_CLASS=1.0,
    )

    # We don't need to compute since we arent testing a successful run
    ic = InitialConditions.new(inputs=test_inputs)
    ic_eulerian = InitialConditions.new(inputs=test_inputs_eulerian)
    hf = HaloCatalog.new(redshift=10.0, inputs=test_inputs, buffer_size=1)
    emissivity_fields = EmissivityFields.new(redshift=10.0, inputs=test_inputs)
    pt = PerturbedField.new(redshift=10.0, inputs=test_inputs)
    pt_p = PerturbedField.new(redshift=11.0, inputs=test_inputs)
    st = TsBox.new(redshift=10.0, inputs=test_inputs)
    st_p = TsBox.new(redshift=11.0, inputs=test_inputs)
    ib_p = IonizedBox.new(redshift=11.0, inputs=test_inputs)

    # PerturbedHaloCatalog
    with pytest.raises(
        ValueError, match="Below Z_HEAT_MAX you must specify the previous_spin_temp"
    ):
        p21c.perturb_halo_catalog(
            initial_conditions=ic,
            halo_catalog=hf,
            previous_ionize_box=ib_p,
        )
    with pytest.raises(
        ValueError, match="Below Z_HEAT_MAX you must specify the previous_ionize_box"
    ):
        p21c.perturb_halo_catalog(
            initial_conditions=ic,
            halo_catalog=hf,
            previous_spin_temp=st_p,
        )

    # EmissivityFields
    with pytest.raises(
        ValueError, match="You must provide initial_conditions for SOURCE_MODEL"
    ):
        p21c.compute_emissivity_fields(
            redshift=10.0, initial_conditions=None, inputs=test_inputs, halo_catalog=hf
        )

    with pytest.raises(
        ValueError, match="You must provide initial_conditions for SOURCE_MODEL"
    ):
        p21c.compute_emissivity_fields(
            redshift=10.0,
            initial_conditions=None,
            inputs=test_inputs_eulerian,
        )

    with pytest.raises(
        ValueError, match="You must provide perturbed_field for SOURCE_MODEL"
    ):
        p21c.compute_emissivity_fields(
            redshift=10.0,
            initial_conditions=ic_eulerian,
            perturbed_field=None,
            inputs=test_inputs_eulerian,
        )

    with pytest.raises(
        ValueError, match="You must provide halo_catalog for SOURCE_MODEL"
    ):
        p21c.compute_emissivity_fields(
            redshift=10.0,
            initial_conditions=ic,
            previous_ionize_box=ib_p,
            previous_spin_temp=st_p,
        )
    with pytest.raises(
        ValueError, match="Below Z_HEAT_MAX you must specify the previous_spin_temp"
    ):
        p21c.compute_emissivity_fields(
            redshift=10.0,
            initial_conditions=ic,
            halo_catalog=hf,
            previous_ionize_box=ib_p,
        )
    with pytest.raises(
        ValueError, match="Below Z_HEAT_MAX you must specify the previous_spin_temp"
    ):
        p21c.compute_emissivity_fields(
            redshift=10.0,
            initial_conditions=ic,
            halo_catalog=hf,
        )

    # RadiationFields
    with pytest.raises(ValueError, match="emissivity_fields_list must be provided"):
        p21c.compute_radiation_fields(
            redshift=10.0,
            previous_ionize_box=ib_p,
            previous_spin_temp=st_p,
        )

    # IonizedBox
    with pytest.raises(
        ValueError,
        match="You need to provide a previous ionized box when redshift < Z_HEAT_MAX",
    ):
        p21c.compute_ionization_field(
            initial_conditions=ic,
            perturbed_field=pt,
            previous_perturbed_field=pt_p,
            emissivity_fields=emissivity_fields,
            spin_temp=st,
        )
    with pytest.raises(
        ValueError,
        match="You need to provide a previous perturbed field when redshift < Z_HEAT_MAX",
    ):
        p21c.compute_ionization_field(
            initial_conditions=ic,
            perturbed_field=pt,
            emissivity_fields=emissivity_fields,
            previous_ionized_box=ib_p,
            spin_temp=st,
        )
    with pytest.raises(
        ValueError, match="EmissivityFields must be provided for SOURCE_MODEL"
    ):
        p21c.compute_ionization_field(
            initial_conditions=ic,
            perturbed_field=pt,
            previous_perturbed_field=pt_p,
            previous_ionized_box=ib_p,
            spin_temp=st,
        )
    with pytest.raises(
        ValueError, match="No spin temperature box given but USE_TS_FLUCT=True"
    ):
        p21c.compute_ionization_field(
            initial_conditions=ic,
            perturbed_field=pt,
            previous_perturbed_field=pt_p,
            emissivity_fields=emissivity_fields,
            previous_ionized_box=ib_p,
        )

    # BrightnessTemp
    with pytest.raises(ValueError, match="USE_TS_FLUCT=True, but have not provided"):
        p21c.brightness_temperature(
            ionized_box=IonizedBox.new(redshift=10.0, inputs=test_inputs),
            perturbed_field=pt,
        )

    # TsBox
    with pytest.raises(ValueError, match="radiation_fields is required"):
        p21c.compute_spin_temperature(
            initial_conditions=ic,
            perturbed_field=pt,
            inputs=test_inputs,
            previous_spin_temp=st_p,
        )

    prev_st = spin_temp_evolution[-2]["spin_temp"]
    emissivity_fields1 = spin_temp_evolution[-1]["emissivity_fields"]
    emissivity_fields2 = spin_temp_evolution[-2]["emissivity_fields"]
    emissivity_fields3 = spin_temp_evolution[-3]["emissivity_fields"]

    rad_setup = setup_radiation_fields(
        redshift=default_input_struct_ts.node_redshifts[-1],
        previous_spin_temp=prev_st,
        emissivity_fields_list=[emissivity_fields1, emissivity_fields2],
    )
    with pytest.raises(
        ValueError,
        match="The redshifts of the input emissivity_fields do not match those of the input rad_setup!",
    ):
        p21c.compute_radiation_fields(
            emissivity_fields_list=[emissivity_fields1, emissivity_fields3],
            redshift=default_input_struct_ts.node_redshifts[-1],
            rad_setup=rad_setup,
        )


def test_none_struct_inputs_raise_before_c(ic, spin_temp_evolution):
    """Test that boxes required by the C code cannot be passed as None (#795).

    Previously these raised obscure cffi TypeErrors or AttributeErrors.
    The generic fallback in compute() is tested in test_output_structs.
    """
    prev, curr = spin_temp_evolution[-2], spin_temp_evolution[-1]
    z = curr["redshift"]
    efs = [prev["emissivity_fields"], curr["emissivity_fields"]]
    no_prev_ts = "You must specify the previous_spin_temp"

    with pytest.raises(ValueError, match=no_prev_ts):
        setup_radiation_fields(redshift=z, emissivity_fields_list=efs)

    rad_setup = setup_radiation_fields(
        redshift=z, emissivity_fields_list=efs, previous_spin_temp=prev["spin_temp"]
    )
    with pytest.raises(ValueError, match=no_prev_ts):
        p21c.compute_radiation_fields(
            redshift=z,
            emissivity_fields_list=efs,
            rad_setup=rad_setup,
            perturbed_field=curr["perturbed_field"],
        )
    with pytest.raises(ValueError, match="You must specify the perturbed_field"):
        p21c.compute_radiation_fields(
            redshift=z,
            emissivity_fields_list=efs,
            rad_setup=rad_setup,
            previous_spin_temp=prev["spin_temp"],
        )
    with pytest.raises(
        ValueError, match="Below Z_HEAT_MAX you must specify the previous_spin_temp"
    ):
        p21c.compute_spin_temperature(
            initial_conditions=ic,
            perturbed_field=curr["perturbed_field"],
            radiation_fields=curr["radiation_fields"],
        )


def test_eulerian_emissivity_fields_without_ics(perturbed_field):
    """Test that Eulerian source models do not need the initial conditions."""
    emissivity_fields = p21c.compute_emissivity_fields(
        redshift=perturbed_field.redshift, perturbed_field=perturbed_field
    )
    assert emissivity_fields.is_computed


@pytest.mark.parametrize("lya_multiple_scattering", [False, True])
@pytest.mark.parametrize("use_mcgs", [False, True])
def test_radiation_fields_with_zero_sfr(
    default_input_struct_ts, redshift, use_mcgs, lya_multiple_scattering
):
    """Test compute_radiation_fields with zero sfr boxes."""
    inputs = default_input_struct_ts.evolve_input_structs(
        USE_MCGS=use_mcgs,
        RECOMB_MODEL="inhomogeneous",
        R_BUBBLE_MAX=50.0,
        LYA_MULTIPLE_SCATTERING=lya_multiple_scattering,
        V_CB_MODEL="FLUCTS" if use_mcgs else "NONE",
        POWER_SPECTRUM="CLASS" if use_mcgs else "EH",
        K_MAX_FOR_CLASS=1.0,
        M_TURN_STELLAR_FEEDBACK=(
            5.0
            if use_mcgs
            else default_input_struct_ts.astro_params.M_TURN_STELLAR_FEEDBACK
        ),
    )

    emissivity_fields1 = EmissivityFields.new(redshift=redshift + 1, inputs=inputs)
    emissivity_fields2 = EmissivityFields.new(redshift=redshift, inputs=inputs)

    # This is needed because the input arrays must be in a computed state.
    fields = ["sfrd_acg", "xray_emissivity"]
    if use_mcgs:
        fields += ["sfrd_mcg", "log10_mturn_mcg_ave"]
    shape = emissivity_fields1.arrays["sfrd_acg"].shape
    array = (
        Array(shape=shape, dtype=np.float32)
        .initialize()
        .with_value(val=np.zeros(shape))
    )
    for emissivity_fields in [emissivity_fields1, emissivity_fields2]:
        for name in fields:
            setattr(emissivity_fields, name, array.computed())
        if use_mcgs:
            emissivity_fields.log10_mturn_mcg_ave = 5.0

    radiation_fields = p21c.compute_radiation_fields(
        emissivity_fields_list=[emissivity_fields1, emissivity_fields2],
        redshift=redshift,
    )

    output_fields = [
        "xray_heating_rate",
        "xray_ionization_rate",
        "xray_lya_flux",
        "lya_flux_continuum",
        "lya_flux_injected",
    ]
    if use_mcgs:
        output_fields += [
            "lyw_flux",
        ]

    for field in output_fields:
        assert np.all(getattr(radiation_fields, field) == 0.0)


def test_setup_radiation_fields_mturn_stellar_feedback_units(tmp_path):
    """Shells beyond source_z_max must compare mturn_MCG against 10**M_TURN_STELLAR_FEEDBACK."""
    from py21cmfast.drivers import single_field as sf

    inputs = p21c.InputParameters.from_template(
        "simple", random_seed=1, node_redshifts=[20.5, 19.5, 18.5]
    ).evolve_input_structs(
        HII_DIM=16,
        DIM=32,
        BOX_LEN=50.0,
        N_THREADS=2,
        USE_TS_FLUCT=True,
        USE_MCGS=True,
        RECOMB_MODEL="inhomogeneous",
        R_BUBBLE_MAX=50.0,
        USE_REIONIZATION_PHOTOHEATING_FEEDBACK=False,
        M_TURN_STELLAR_FEEDBACK=7.5,
        F_STAR7_MCG=-2.0,
        USE_METALLICITY=False,
        V_CB_MODEL="AVG-AUTO",
        Z_HEAT_MAX=20.0,
    )
    ic = p21c.compute_initial_conditions(inputs=inputs)
    coevals = p21c.run_coeval(
        inputs=inputs,
        out_redshifts=[20.5, 19.5],
        cache=p21c.OutputCache(tmp_path),
        write=False,
        regenerate=True,
        initial_conditions=ic,
    )
    pf = p21c.perturb_field(redshift=18.5, inputs=inputs, initial_conditions=ic)
    last = coevals[-1]
    emiss = sf.compute_emissivity_fields(
        redshift=18.5,
        inputs=inputs,
        initial_conditions=ic,
        perturbed_field=pf,
        previous_spin_temp=last.ts_box,
        previous_ionize_box=last.ionized_box,
    )
    rad_setup = sf.setup_radiation_fields(
        redshift=18.5,
        emissivity_fields_list=[c.emissivity_fields for c in coevals] + [emiss],
        previous_spin_temp=last.ts_box,
    )
    from py21cmfast.wrapper import cfuncs

    zpp = np.asarray(rad_setup.zpp_avg)
    mturn = np.asarray(rad_setup.ave_log10_MturnLW)
    beyond = zpp >= rad_setup.source_z_max
    assert np.any(beyond)
    expected = np.array(
        [
            np.log10(
                max(
                    cfuncs.get_molecular_cooling_threshold_with_feedbacks(
                        inputs=inputs,
                        redshifts=float(z),
                        J_LW_21=0.0,
                        v_cb=inputs.cosmo_tables.V_CB_AVG,
                    ),
                    10**inputs.astro_params.M_TURN_STELLAR_FEEDBACK,
                )
            )
            for z in zpp[beyond]
        ]
    )
    np.testing.assert_allclose(mturn[beyond], expected, rtol=1e-6)
