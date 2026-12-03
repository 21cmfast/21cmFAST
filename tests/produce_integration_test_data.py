"""
Produce integration test data.

THis data is tested by the `test_integration_features.py`
tests. One thing to note here is that all redshifts are reasonably high.

This is necessary, because low redshifts mean that neutral fractions are small,
and then numerical noise gets relatively more important, and can make the comparison
fail at the tens-of-percent level.
"""

import logging
import tempfile
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import h5py
import matplotlib.pyplot as plt
import numpy as np
import tyro
from astropy import units as un
from powerbox import get_power
from rich.console import Console
from rich.rule import Rule

from py21cmfast import (
    Coeval,
    InputParameters,
    LightCone,
    OutputCache,
    SimulationOptions,
    compute_initial_conditions,
    get_logspaced_redshifts,
    perturb_field,
    plotting,
    run_coeval,
    run_lightcone,
)
from py21cmfast.lightconers import RectilinearLightconer
from py21cmfast.wrapper.outputs import (
    BrightnessTemp,
    IonizedBox,
    OutputStruct,
    PerturbedField,
    TsBox,
)


def assert_reference_fields(group: h5py.Group, expected: Iterable[str]) -> None:
    """Require the complete dataset inventory before reading physical references.

    Parameters
    ----------
    group
        Reference group for one simulation configuration.
    expected
        Dataset names required by that configuration, independently of stored data.
    """
    actual, required = set(group), set(expected)
    location = f"{group.file.filename}:{group.name}"
    assert not (missing := required - actual), (
        f"Missing reference fields in {location}: {sorted(missing)}"
    )
    assert not (extra := actual - required), (
        f"Unexpected reference fields in {location}: {sorted(extra)}"
    )
    for name in sorted(required):
        assert isinstance(group[name], h5py.Dataset), (
            f"Reference {location}/{name} must be a dataset."
        )


def field_unit(boxes: Iterable[OutputStruct], name: str) -> un.UnitBase:
    """Read a field's declared unit without loading its numerical array."""
    for box in boxes:
        if name in box.arrays:
            unit = box.arrays[name].unit
            if unit is None:
                raise ValueError(f"The field {name!r} has no unit metadata.")
            return unit
    raise KeyError(f"No output struct contains the field {name!r}.")


def write_quantity(group: h5py.Group, name: str, quantity: un.Quantity) -> h5py.Dataset:
    """Store numerical samples with an explicit, parseable unit attribute."""
    if not isinstance(quantity, un.Quantity):
        raise TypeError(f"The reference {name!r} must be an Astropy Quantity.")
    dataset = group.create_dataset(name, data=quantity.value)
    dataset.attrs["unit"] = quantity.unit.to_string()
    return dataset


def read_quantity(dataset: h5py.Dataset) -> un.Quantity:
    """Load a typed reference, rejecting absent or invalid unit metadata."""
    if "unit" not in dataset.attrs:
        raise ValueError(f"Reference {dataset.name!r} has no unit metadata.")
    stored_unit = dataset.attrs["unit"]
    if not isinstance(stored_unit, str | bytes):
        raise TypeError(f"Reference {dataset.name!r} has invalid unit metadata.")
    if isinstance(stored_unit, bytes):
        stored_unit = stored_unit.decode("utf-8")
    return un.Quantity(dataset[...], un.Unit(stored_unit), dtype=None, copy=False)


def power_spectrum(
    field: un.Quantity, boxlength: un.Quantity
) -> tuple[un.Quantity, un.Quantity]:
    """Attach field-squared times volume units to the existing power estimator."""
    result = get_power(
        field.value,
        boxlength=boxlength.to_value(un.Mpc),
        bins_upto_boxlen=True,
        vol_normalised_power=True,
    )
    return (
        un.Quantity(result.power, field.unit**2 * un.Mpc**field.ndim, copy=False),
        un.Quantity(result.bin_avg, un.Mpc**-1, copy=False),
    )


cns = Console()
logger = logging.getLogger("py21cmfast")
logging.basicConfig()

SEED = 12345
DATA_PATH = Path(__file__).parent / "test_data"

DEFAULT_INPUTS_TESTRUNS = {
    # SimulationOptions
    "HII_DIM": 50,
    "DIM": 150,
    "BOX_LEN": 100,
    "SAMPLER_MIN_MASS": 1e9,
    "ZPRIME_STEP_FACTOR": 1.04,
    # MatterOptions
    "SOURCE_MODEL": "E-INTEGRAL",  # We should consider which model is best for test defaults
    # AstroOptions
    "USE_EXP_FILTER": False,
    "CELL_RECOMB": False,
    "USE_TS_FLUCT": False,
    "USE_UPPER_STELLAR_TURNOVER": False,
    "USE_METALLICITY": False,
    "N_THREADS": 2,
}

LIGHTCONE_FIELDS = [
    "density",
    "velocity_z",
    "spin_temperature",
    "xray_ionised_fraction",
    "J_21_LW",
    "kinetic_temp_neutral",
    "ionisation_rate_G12",
    "cumulative_recombinations",
    "neutral_fraction",
    "z_reion",
    "brightness_temp",
]

COEVAL_FIELDS = LIGHTCONE_FIELDS.copy()
COEVAL_FIELDS.insert(COEVAL_FIELDS.index("spin_temperature"), "lowres_vx_2LPT")
COEVAL_FIELDS.insert(COEVAL_FIELDS.index("spin_temperature"), "lowres_vx")
COEVAL_FIELDS.insert(COEVAL_FIELDS.index("spin_temperature"), "lowres_density")

# These fields have vanishing means, so compare their RMS in coeval references.
RMS_FIELDS = {"density", "velocity_z", "lowres_density", "lowres_vx", "lowres_vx_2LPT"}

OPTIONS_TESTRUNS = {
    "simple": [18, {}],
    "no-mdz": [
        18,
        {"SOURCE_MODEL": "CONST-ION-EFF"},
    ],
    "mcgs": [
        18,
        {
            "USE_MCGS": True,
            "RECOMB_MODEL": "inhomogeneous",
            "R_BUBBLE_MAX": 50.0,
            "USE_TS_FLUCT": True,
            "M_TURN_STELLAR_FEEDBACK": 5.0,
            "Z_HEAT_MAX": 25,
            "ZPRIME_STEP_FACTOR": 1.1,
            "N_THREADS": 4,
            "V_CB_MODEL": "FLUCTS",
            "POWER_SPECTRUM": "CLASS",
            "K_MAX_FOR_CLASS": 1.0,
            "USE_REIONIZATION_PHOTOHEATING_FEEDBACK": True,
        },
    ],
    "mcgs_gamma_approx": [
        18,
        {
            "USE_MCGS": True,
            "RECOMB_MODEL": "inhomogeneous",
            "R_BUBBLE_MAX": 50.0,
            "USE_TS_FLUCT": True,
            "M_TURN_STELLAR_FEEDBACK": 5.0,
            "Z_HEAT_MAX": 25,
            "ZPRIME_STEP_FACTOR": 1.1,
            "N_THREADS": 4,
            "INTEGRATION_METHOD_MCGS": "GAMMA-APPROX",
            "INTEGRATION_METHOD_ACGS": "GAMMA-APPROX",
            "V_CB_MODEL": "FLUCTS",
            "POWER_SPECTRUM": "CLASS",
            "K_MAX_FOR_CLASS": 1.0,
            "USE_REIONIZATION_PHOTOHEATING_FEEDBACK": True,
        },
    ],
    "ts": [
        18,
        {"USE_TS_FLUCT": True},
    ],
    "ts_nomdz": [
        18,
        {"USE_TS_FLUCT": True, "SOURCE_MODEL": "CONST-ION-EFF"},
    ],
    "homo": [
        18,
        {
            "RECOMB_MODEL": "homogeneous",
            "CELL_RECOMB": True,
            "R_BUBBLE_MAX": 50.0,
        },
    ],
    "inhomo": [
        18,
        {
            "RECOMB_MODEL": "inhomogeneous",
            "R_BUBBLE_MAX": 50.0,
        },
    ],
    "inhomo_ts": [
        18,
        {
            "RECOMB_MODEL": "inhomogeneous",
            "USE_TS_FLUCT": True,
            "R_BUBBLE_MAX": 50.0,
        },
    ],
    "sampler": [
        18,
        {
            "SOURCE_MODEL": "CHMF-SAMPLER",
        },
    ],
    "sampler_hires": [
        18,
        {
            "SOURCE_MODEL": "CHMF-SAMPLER",
            "PERTURB_ON_HIGH_RES": True,
        },
    ],
    "fixed_halogrids": [
        18,
        {
            "SOURCE_MODEL": "L-INTEGRAL",
        },
    ],
    "sampler_mcgs": [
        18,
        {
            "SOURCE_MODEL": "CHMF-SAMPLER",
            "USE_MCGS": True,
            "USE_TS_FLUCT": True,
            "RECOMB_MODEL": "inhomogeneous",
            "R_BUBBLE_MAX": 50.0,
            "V_CB_MODEL": "FLUCTS",
            "POWER_SPECTRUM": "CLASS",
            "M_TURN_STELLAR_FEEDBACK": 5.0,
            "K_MAX_FOR_CLASS": 1.0,
            "USE_REIONIZATION_PHOTOHEATING_FEEDBACK": True,
        },
    ],
    "sampler_ts": [
        18,
        {
            "SOURCE_MODEL": "CHMF-SAMPLER",
            "USE_TS_FLUCT": True,
        },
    ],
    "sampler_ir": [
        18,
        {
            "SOURCE_MODEL": "CHMF-SAMPLER",
            "RECOMB_MODEL": "inhomogeneous",
            "R_BUBBLE_MAX": 50.0,
        },
    ],
    "sampler_ts_ir": [
        18,
        {
            "SOURCE_MODEL": "CHMF-SAMPLER",
            "USE_TS_FLUCT": True,
            "RECOMB_MODEL": "inhomogeneous",
            "R_BUBBLE_MAX": 50.0,
        },
    ],
    "sampler_ts_ir_onethread": [
        18,
        {
            "SOURCE_MODEL": "CHMF-SAMPLER",
            "USE_TS_FLUCT": True,
            "RECOMB_MODEL": "inhomogeneous",
            "R_BUBBLE_MAX": 50.0,
            "N_THREADS": 1,
        },
    ],
    "sampler_noncubic": [
        18,
        {
            "SOURCE_MODEL": "CHMF-SAMPLER",
            "NON_CUBIC_FACTOR": 1.2,
        },
    ],
    "dexm": [
        18,
        {
            "SOURCE_MODEL": "DEXM-ESF",
        },
    ],
    "photoncons-z": [
        12,
        {
            "PHOTON_CONS_TYPE": "z-photoncons",
        },
    ],
    "minimize_mem": [
        18,
        {
            "RECOMB_MODEL": "inhomogeneous",
            "R_BUBBLE_MAX": 50.0,
            "MINIMIZE_MEMORY": True,
        },
    ],
    "fftw_wisdom": [18, {"USE_FFTW_WISDOM": True}],
    "multiple_scattering": [
        18,
        {
            "LYA_MULTIPLE_SCATTERING": True,
            "SOURCE_MODEL": "L-INTEGRAL",
            "USE_TS_FLUCT": True,
        },
    ],
    "multiple_scattering_mcgs": [
        18,
        {
            "LYA_MULTIPLE_SCATTERING": True,
            "SOURCE_MODEL": "L-INTEGRAL",
            "USE_TS_FLUCT": True,
            "USE_MCGS": True,
            "RECOMB_MODEL": "inhomogeneous",
            "N_THREADS": 4,
            "V_CB_MODEL": "FLUCTS",
            "POWER_SPECTRUM": "CLASS",
            "K_MAX_FOR_CLASS": 1.0,
            "R_BUBBLE_MAX": 50.0,
            "M_TURN_STELLAR_FEEDBACK": 5.0,
            "USE_REIONIZATION_PHOTOHEATING_FEEDBACK": True,
        },
    ],
}

if len(set(OPTIONS_TESTRUNS.keys())) != len(list(OPTIONS_TESTRUNS.keys())):
    raise ValueError("There is a non-unique option name!")

OPTIONS_PT = {
    "simple": [10, {}],
    "no2lpt": [10, {"PERTURB_ALGORITHM": "ZELDOVICH"}],
    "linear": [10, {"PERTURB_ALGORITHM": "LINEAR"}],
    "highres": [10, {"PERTURB_ON_HIGH_RES": True}],
}

if len(set(OPTIONS_PT.keys())) != len(list(OPTIONS_PT.keys())):
    raise ValueError("There is a non-unique option_pt name!")


def get_node_z(redshift, lc=False, **kwargs):
    """Get the node redshifts we want to use for test runs.

    Values for the spacing and maximum go kwargs --> test defaults --> struct defaults
    """
    if "node_redshifts" in kwargs:
        return kwargs["node_redshifts"]

    node_redshifts = None
    max_redshift = redshift + 2
    if (
        kwargs.get("USE_TS_FLUCT", False)
        or kwargs.get("RECOMB_MODEL", "none") != "none"
    ):
        max_redshift = kwargs.get(
            "Z_HEAT_MAX",
            DEFAULT_INPUTS_TESTRUNS.get(
                "Z_HEAT_MAX", SimulationOptions.new().Z_HEAT_MAX
            ),
        )

    if (
        lc
        or kwargs.get("USE_TS_FLUCT", False)
        or kwargs.get("RECOMB_MODEL", "none") != "none"
    ):
        node_redshifts = get_logspaced_redshifts(
            min_redshift=redshift,
            max_redshift=max_redshift,
            z_step_factor=kwargs.get(
                "ZPRIME_STEP_FACTOR",
                DEFAULT_INPUTS_TESTRUNS.get(
                    "ZPRIME_STEP_FACTOR", SimulationOptions.new().ZPRIME_STEP_FACTOR
                ),
            ),
        )
    return node_redshifts


def get_all_options_struct(redshift, lc=False, **kwargs):
    node_redshifts = get_node_z(redshift, lc=lc, **kwargs)
    kwargs.pop("node_redshifts", None)  # Remove node_redshifts from kwargs if present

    inputs = InputParameters(
        node_redshifts=node_redshifts,
        random_seed=SEED,
    ).evolve_input_structs(
        **{
            **DEFAULT_INPUTS_TESTRUNS,
            **kwargs,
        }
    )

    options = {"inputs": inputs}
    if not lc:
        options["out_redshifts"] = redshift
    return options


def produce_coeval_power_spectra(redshift: float, cache: OutputCache, **kwargs):
    options = get_all_options_struct(redshift, lc=False, **kwargs)
    cns.print("\tRunning Coeval")
    [coeval] = run_coeval(
        write=True,  # write so that perturbed fields and halos can be cached.
        regenerate=True,
        cache=cache,
        **options,
    )
    p = {}

    fields_to_compute = COEVAL_FIELDS[:]
    if options["inputs"].astro_options.RECOMB_MODEL == "homogeneous":
        # Do not compute power spectrum of cumulative_recombinations
        # if RECOMB_MODEL == "homogeneous", since that field is just a single number
        # in this case
        fields_to_compute.remove("cumulative_recombinations")

    for field in fields_to_compute:
        if hasattr(coeval, field):
            quantity = un.Quantity(
                getattr(coeval, field),
                field_unit(coeval.output_structs.values(), field),
                dtype=None,
                copy=False,
            )
            p[field], k = power_spectrum(
                quantity, coeval.simulation_options.BOX_LEN * un.Mpc
            )

    return k, p, coeval


def get_lc_fields(inputs):
    quantities = LIGHTCONE_FIELDS[:]
    if not inputs.astro_options.USE_TS_FLUCT:
        [
            quantities.remove(k)
            for k in (
                "spin_temperature",
                "xray_ionised_fraction",
                "kinetic_temp_neutral",
            )
        ]
    if not inputs.astro_options.USE_MCGS:
        quantities.remove("J_21_LW")
    if inputs.astro_options.RECOMB_MODEL == "none":
        quantities.remove("cumulative_recombinations")

    return quantities


def get_power_fields(
    inputs: InputParameters, *, kind: Literal["coeval", "lightcone"]
) -> set[str]:
    """Identify required power fields from configuration, not surviving references.

    Parameters
    ----------
    inputs
        Inputs selected by the integration-test configuration.
    kind
        Coeval or lightcone reference group being checked.

    Returns
    -------
    set of str
        Required fields, accounting for optional thermal and initial-condition data.
    """
    fields = set(get_lc_fields(inputs))
    if kind == "coeval":
        fields.add("lowres_density")
        if not inputs.matter_options.PERTURB_ON_HIGH_RES:
            fields.add("lowres_vx")
            if inputs.matter_options.PERTURB_ALGORITHM == "2LPT":
                fields.add("lowres_vx_2LPT")
        if inputs.astro_options.RECOMB_MODEL == "homogeneous":
            # Coeval homogeneous recombinations are scalar, not a spatial field.
            fields.remove("cumulative_recombinations")
    return fields


def get_global_fields(
    inputs: InputParameters, *, kind: Literal["coeval", "lightcone"]
) -> set[str]:
    """Select global comparisons for the fields enabled by a configuration.

    Coeval references include the initial-condition fields and use RMS for
    zero-mean fields. Homogeneous recombinations are scalar, so they have a
    global comparison even though they have no coeval power spectrum.
    Lightcone references use existing global means, omitting density and
    velocity because their scales are covered by the coeval RMS comparisons.

    Parameters
    ----------
    inputs
        Inputs for the integration-test configuration.
    kind
        Coeval or lightcone comparison.

    Returns
    -------
    set of str
        Fields whose means or RMS values must be compared.
    """
    fields = set(get_lc_fields(inputs))
    if kind == "coeval":
        fields |= get_power_fields(inputs, kind="coeval")
    else:
        fields -= {"density", "velocity_z"}
    return fields


def coeval_global_quantities(coeval: Coeval) -> dict[str, un.Quantity]:
    """Return unit-aware box means, using RMS for fields whose means vanish.

    Parameters
    ----------
    coeval
        Populated coeval output from the integration configuration.

    Returns
    -------
    dict of str to Quantity
        One physical statistic for each enabled comparison field.
    """
    quantities = {}
    for name in sorted(get_global_fields(coeval.inputs, kind="coeval")):
        values = getattr(coeval, name)
        if name in RMS_FIELDS:
            value = np.sqrt(np.mean(np.square(values, dtype=np.float64)))
        else:
            value = np.mean(values, dtype=np.float64)
        quantities[name] = un.Quantity(
            value, field_unit(coeval.output_structs.values(), name)
        )
    return quantities


def lightcone_global_quantities(lightcone: LightCone) -> dict[str, un.Quantity]:
    """Attach declared units to the existing global lightcone means.

    Parameters
    ----------
    lightcone
        Populated lightcone output, including its global histories.

    Returns
    -------
    dict of str to Quantity
        Global histories for the fields selected by the configuration.
    """
    units = lightcone_field_units(lightcone)
    return {
        name: un.Quantity(lightcone.global_quantities[name], units[name])
        for name in sorted(get_global_fields(lightcone.inputs, kind="lightcone"))
    }


def lightcone_field_units(lightcone: LightCone) -> dict[str, un.UnitBase]:
    """Resolve lightcone field units from the corresponding output declarations."""
    inputs = lightcone.inputs
    definitions = [
        cls.new(inputs=inputs, redshift=inputs.node_redshifts[0])
        for cls in (PerturbedField, IonizedBox, BrightnessTemp)
    ]
    if inputs.astro_options.USE_TS_FLUCT:
        definitions.append(TsBox.new(inputs=inputs, redshift=inputs.node_redshifts[0]))
    names = set(LIGHTCONE_FIELDS) & lightcone.lightcones.keys()
    names |= get_global_fields(inputs, kind="lightcone")
    return {name: field_unit(definitions, name) for name in names}


def produce_lc_power_spectra(redshift: float, cache: OutputCache, **kwargs):
    options = get_all_options_struct(redshift, lc=True, **kwargs)

    cns.print("\tRunning Lightcone")
    node_z = options["inputs"].node_redshifts

    quantities = get_lc_fields(options["inputs"])
    lcn = RectilinearLightconer.between_redshifts(
        min_redshift=node_z[-1] + 0.2,
        max_redshift=node_z[0] - 0.2,
        quantities=quantities,
        resolution=options["inputs"].simulation_options.cell_size,
    )

    lightcone = run_lightcone(
        lightconer=lcn,
        write=True,  # write so that perturbed fields and halos can be cached.
        regenerate=True,
        cache=cache,
        **options,
    )

    p = {}
    units = lightcone_field_units(lightcone)
    for field in LIGHTCONE_FIELDS:
        if field in lightcone.lightcones:
            quantity = un.Quantity(
                lightcone.lightcones[field], units[field], dtype=None, copy=False
            )
            p[field], k = power_spectrum(
                quantity, un.Quantity(lightcone.lightcone_dimensions, un.Mpc)
            )

    return k, p, lightcone


def produce_perturb_field_data(redshift, **kwargs):
    options = get_all_options_struct(redshift, lc=False, **kwargs)
    del options["out_redshifts"]

    init_box = compute_initial_conditions(**options)
    pt_box = perturb_field(redshift=redshift, initial_conditions=init_box)
    density = pt_box.arrays["density"].get_quantity().to(un.dimensionless_unscaled)
    # Preserve the historical histogram coordinate: one stored unit is 10^-16 Mpc/s.
    velocity = (
        pt_box.arrays["velocity_z"].get_quantity().to(un.Unit(1e-16 * un.Mpc / un.s))
    )
    boxlength = options["inputs"].simulation_options.BOX_LEN * un.Mpc
    p_dens, k_dens = power_spectrum(density, boxlength)
    p_vel, k_vel = power_spectrum(velocity, boxlength)

    def hist(data: un.Quantity, xmin: float, xmax: float, nbins: int):
        bins, edges = np.histogram(
            data.value,
            bins=np.linspace(xmin, xmax, nbins),
            range=[xmin, xmax],
            density=True,
        )

        left, right = edges[:-1], edges[1:]

        X = np.array([left, right]).T.flatten()
        Y = np.array([bins, bins]).T.flatten()
        return un.Quantity(X, data.unit), un.Quantity(Y, data.unit**-1)

    X_dens, Y_dens = hist(density, -0.8, 2.0, 50)
    X_vel, Y_vel = hist(velocity, -2, 2, 50)

    return k_dens, p_dens, k_vel, p_vel, X_dens, Y_dens, X_vel, Y_vel, init_box


def get_filename(kind, name):
    # get sorted keys
    fname = f"{kind}_{name}.h5"
    return DATA_PATH / fname


def produce_power_spectra_for_tests(
    name, redshift, force, direc, **kwargs
) -> tuple[Path, Coeval | None, LightCone | None]:
    fname = get_filename("power_spectra", name)

    # Need to manually remove it, otherwise h5py tries to add to it
    if fname.exists():
        if force:
            fname.unlink()
        else:
            cns.print(
                f"\t[orange]:warning: Skipping {fname} because it already exists."
            )
            return fname, None, None

    # For tests, we *don't* want to use cached boxes, but we also want to use the
    # cache between the power spectra and lightcone. So we create a temporary
    # directory in which to cache results.
    cns.print(f"\tOptions: {kwargs}")
    k, p, coeval = produce_coeval_power_spectra(
        redshift, cache=OutputCache(direc), **kwargs
    )
    k_l, p_l, lc = produce_lc_power_spectra(
        redshift, cache=OutputCache(direc), **kwargs
    )

    with h5py.File(fname, "w") as fl:
        for key, v in kwargs.items():
            fl.attrs[key] = v

        fl.attrs["HII_DIM"] = coeval.simulation_options.HII_DIM
        fl.attrs["DIM"] = coeval.simulation_options.DIM
        fl.attrs["BOX_LEN"] = coeval.simulation_options.BOX_LEN

        coeval_grp = fl.create_group("coeval")
        write_quantity(coeval_grp, "k", k)
        for key, val in p.items():
            write_quantity(coeval_grp, f"power_{key}", val)

        for key, value in coeval_global_quantities(coeval).items():
            write_quantity(coeval_grp, f"global_{key}", value)

        lc_grp = fl.create_group("lightcone")
        write_quantity(lc_grp, "k", k_l)
        for key, val in p_l.items():
            write_quantity(lc_grp, f"power_{key}", val)

        for key, value in lightcone_global_quantities(lc).items():
            write_quantity(lc_grp, f"global_{key}", value)
        if lc.inputs.matter_options.POWER_SPECTRUM == "CLASS":
            cosmo_tbls_grp = fl.create_group("cosmo_tables")
            trans_density_grp = cosmo_tbls_grp.create_group("transfer_density")
            trans_density_grp["x_values"] = (
                lc.inputs.cosmo_tables.transfer_density.x_values
            )
            trans_density_grp["y_values"] = (
                lc.inputs.cosmo_tables.transfer_density.y_values
            )

    cns.print(f"\tProduced {fname}")
    return fname, coeval, lc


def produce_data_for_perturb_field_tests(name, redshift, force, **kwargs):
    (
        k_dens,
        p_dens,
        k_vel,
        p_vel,
        X_dens,
        Y_dens,
        X_vel,
        Y_vel,
        init_box,
    ) = produce_perturb_field_data(redshift, **kwargs)

    fname = get_filename("perturb_field_data", name)

    # Need to manually remove it, otherwise h5py tries to add to it
    if fname.exists():
        if force:
            fname.unlink()
        else:
            return fname

    with h5py.File(fname, "w") as fl:
        for k, v in kwargs.items():
            fl.attrs[k] = v

        fl.attrs["HII_DIM"] = init_box.simulation_options.HII_DIM
        fl.attrs["DIM"] = init_box.simulation_options.DIM
        fl.attrs["BOX_LEN"] = init_box.simulation_options.BOX_LEN

        write_quantity(fl, "power_dens", p_dens)
        write_quantity(fl, "k_dens", k_dens)

        write_quantity(fl, "power_vel", p_vel)
        write_quantity(fl, "k_vel", k_vel)

        write_quantity(fl, "pdf_dens", Y_dens)
        write_quantity(fl, "x_dens", X_dens)

        write_quantity(fl, "pdf_vel", Y_vel)
        write_quantity(fl, "x_vel", X_vel)

    cns.print(f"\tProduced {fname}")
    return fname


def failure_stats(test, truth, inputs, abs_tol, rel_tol, name):
    """Compare test with truth.

    Return (summary, message) describing where they differ beyond tolerance,
    or None if they agree.
    """
    sel_failed = np.fabs(truth - test) > (abs_tol + np.fabs(truth) * rel_tol)

    if not np.any(sel_failed):
        return None

    failed_idx = np.where(sel_failed)
    abs_diff = np.fabs(truth - test)
    rel_diff = np.divide(
        abs_diff,
        truth,
        out=np.full_like(abs_diff, np.inf),
        where=(truth != 0),
    )
    message = (
        f"{name}: atol {abs_tol} rtol {rel_tol} failed {sel_failed.sum()} of {sel_failed.size} {sel_failed.sum() / sel_failed.size * 100:.4f}\n"
        f"subcube of failures [min] [max] {[f.min() for f in failed_idx]} {[f.max() for f in failed_idx]}\n"
        f"failure range truth ({truth[sel_failed].min():.3e},{truth[sel_failed].max():.3e}) test ({test[sel_failed].min():.3e},{test[sel_failed].max():.3e})\n"
        f"max abs diff of failures {abs_diff[sel_failed].max():.4e} relative {rel_diff[sel_failed].max():.4e}\n"
    )

    failed_inp = [
        inp[sel_failed if inp.shape == test.shape else failed_idx[i]]
        for i, inp in enumerate(inputs)
    ]
    for i, _inp in enumerate(inputs):
        message += f"failure range of inputs axis {i} {failed_inp[i].min():.4e} {failed_inp[i].max():.2e}\n"

    message += "----- First 10 -----\n"
    for j in range(min(10, sel_failed.sum())):
        input_arr = [f"{finp[j]:.4e}" for i, finp in enumerate(failed_inp)]
        message += (
            f"CRD {input_arr}"
            + f"  {truth[sel_failed].flatten()[j]:.4e} {test[sel_failed].flatten()[j]:.4e}\n"
        )

    summary = (
        f"{name} {sel_failed.sum()}/{sel_failed.size} "
        f"(max rel {rel_diff[sel_failed].max():.4e})"
    )
    return summary, message


def print_failure_stats(test, truth, inputs, abs_tol, rel_tol, name):
    """Warn with the failure details if test and truth differ; return whether they do."""
    stats = failure_stats(test, truth, inputs, abs_tol, rel_tol, name)
    if stats is None:
        return False
    warnings.warn(stats[1], stacklevel=2)
    return True


CASE_CHOICES = Literal[tuple(OPTIONS_TESTRUNS.keys())]


def go(
    log_level: Literal["WARNING", "DEBUG", "INFO", "ERROR", "CRITICAL"] = "WARNING",
    force: bool = False,
    remove: bool = True,
    pt_only: bool = False,
    no_pt: bool = False,
    plot_dir: str | None = "./integration-test-plots/",
    names: tuple[CASE_CHOICES, ...] = tuple(OPTIONS_TESTRUNS.keys()),
):
    cns.print(Rule("[bold][purple]Reproducing Integration Test Data!"))

    logger.setLevel(log_level.upper())

    if names != list(OPTIONS_TESTRUNS.keys()):
        remove = False
        force = True

    if pt_only or no_pt:
        remove = False

    # For tests, we *don't* want to use cached boxes, but we also want to use the
    # cache between the power spectra and lightcone. So we create a temporary
    # directory in which to cache results.
    direc = tempfile.mkdtemp()
    fnames = []

    if not pt_only:
        # While we're making the lightcones / coevals, take the opportunity to make some
        # nice plots of the fields.
        bt_coeval_fig, bt_coeval_ax = plt.subplots(
            int(np.ceil(np.sqrt(len(names)))),
            int(np.ceil(np.sqrt(len(names)))),
            figsize=(12, 12),
            sharex=True,
            sharey=True,
            gridspec_kw={"hspace": 0.1, "wspace": 0.1},
            layout="constrained",
            squeeze=False,
        )

        bt_lc_fig, bt_lc_ax = plt.subplots(
            len(names),
            1,
            figsize=(12, 3 * len(names)),
            sharex=True,
            sharey=True,
            gridspec_kw={"hspace": 0.1, "wspace": 0.1},
            layout="constrained",
            squeeze=False,
        )

        for i, name in enumerate(names):
            cns.print(f"Running case '{name}'... [{i + 1}/{len(names)}]")
            redshift = OPTIONS_TESTRUNS[name][0]
            kwargs = OPTIONS_TESTRUNS[name][1]

            fname, coeval, lc = produce_power_spectra_for_tests(
                name, redshift, force, direc, **kwargs
            )
            fnames.append(fname)

            # Make a coeval plot for _this_ case with all the fields...
            if coeval is not None and plot_dir is not None:
                fig, ax = plt.subplots(
                    1,
                    len(COEVAL_FIELDS),
                    figsize=(3 * len(COEVAL_FIELDS), 4),
                    gridspec_kw={"hspace": 0, "wspace": 0},
                    sharex=True,
                    sharey=True,
                    layout="constrained",
                )
                for j, field in enumerate(COEVAL_FIELDS):
                    if hasattr(coeval, field):
                        plotting.coeval_sliceplot(coeval, kind=field, fig=fig, ax=ax[j])
                        ax[j].set_title(field)
                    else:
                        ax[j].set_axis_off()

                fig.savefig(f"{plot_dir}/coeval-sliceplots-{name}.pdf")
                plt.close(fig)

                # Now plot the brightness temperature coeval with other cases.
                plotting.coeval_sliceplot(
                    coeval,
                    kind="brightness_temp",
                    ax=bt_coeval_ax.flatten()[i],
                    fig=bt_coeval_fig,
                )
                bt_coeval_ax.flatten()[i].text(
                    0.1,
                    0.9,
                    name,
                    transform=bt_coeval_ax.flatten()[i].transAxes,
                    color="white",
                )

            # Make a lightcone plot for _this_ case with all the fields...
            if lc is not None and plot_dir is not None:
                fig, ax = plt.subplots(
                    len(LIGHTCONE_FIELDS),
                    1,
                    figsize=(8, 3 * len(LIGHTCONE_FIELDS)),
                    sharex=True,
                    sharey=True,
                    gridspec_kw={"wspace": 0, "hspace": 0},
                    layout="constrained",
                )
                for j, field in enumerate(LIGHTCONE_FIELDS):
                    if field in lc.lightcones:
                        plotting.lightcone_sliceplot(lc, kind=field, fig=fig, ax=ax[j])
                        ax[j].set_title(field)
                    else:
                        ax[j].set_axis_off()

                fig.savefig(f"{plot_dir}/lightcone-sliceplots-{name}.pdf")
                plt.close(fig)

                plotting.lightcone_sliceplot(
                    lc, kind="brightness_temp", ax=bt_lc_ax.flatten()[i], fig=bt_lc_fig
                )
                bt_lc_ax.flatten()[i].text(
                    0.1,
                    0.9,
                    name,
                    transform=bt_lc_ax.flatten()[i].transAxes,
                    color="white",
                )

        if plot_dir is not None:
            bt_coeval_fig.savefig(f"{plot_dir}/coeval-brightness-temp-allcases.pdf")
            bt_lc_fig.savefig(f"{plot_dir}/lc-brightness-temp-allcases.pdf")

    cns.print("[green]:tick: Finished producing Coeval and Lightcone power spectra.")

    if not no_pt:
        cns.print("Running perturb_field test data...")
        fnames.extend(
            produce_data_for_perturb_field_tests(name, redshift, force, **kwargs)
            for name, (redshift, kwargs) in OPTIONS_PT.items()
        )
    # Remove extra files
    if not ((names != list(OPTIONS_TESTRUNS.keys())) or pt_only or no_pt):
        all_files = DATA_PATH.glob("*")
        for fl in all_files:
            if fl not in fnames:
                if remove:
                    cns.print(f"[orange]Removing old file: {fl}")
                    fl.unlink()
                else:
                    cns.print(
                        f":warning: File is now redundant and can be removed: {fl}"
                    )


if __name__ == "__main__":
    tyro.cli(go)
