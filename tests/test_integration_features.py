"""
Large-scale tests which test code updates against previously-run "golden" results.

The idea here is that any new updates (except for major versions) should be non-breaking;
firstly, they should not break the API, so that the tests should run without crashing without
being changed.
Secondly, the actual results of running the basic functions should remain the same for
the same input code, except for potential bug-fixes. In these cases, these tests should
pick these changes up. The test data should then be changed to reflect the new gold
standard, and if applicable, a new test should be written that reflects the previous
broken code.
Thirdly, it enforces that new features, where possible, are added in such a way as to
keep the default behaviour constant. That is, the tests here should *not* run the added
feature, and therefore should continue to produce the same test results regardless of
the new feature added. The new feature should be accompanied by its own tests, whether
in this or another test module. If a new feature *must* be included by default, then
it must be implemented in a new major version of the code, at which point the test data
is able to be updated.

Comparison tests here are meant to be as small as possible while attempting to form
a reasonable test: they should be of reduced data such as power spectra or global xHI
measurements, and they should be generated with small simulations.
"""

import logging

import h5py
import matplotlib as mpl
import numpy as np
import pytest
from astropy import units as un
from astropy.tests.helper import assert_quantity_allclose

from py21cmfast import Coeval, LightCone, OutputCache
from py21cmfast.wrapper.inputs import Table1D

from . import produce_integration_test_data as prd
from .produce_integration_test_data import assert_reference_fields, read_quantity

logger = logging.getLogger("py21cmfast")
logger.setLevel(logging.INFO)

options = list(prd.OPTIONS_TESTRUNS.keys())
# These configs test CONST-ION-EFF / GAMMA-APPROX with the default HMF,
# which intentionally triggers the EPS conditional mass function advisory.
_EPS_CONFIGS = ("no-mdz", "ts_nomdz", "mcgs_gamma_approx")
_EPS_FILTER = pytest.mark.filterwarnings(
    "ignore:^Your model .*uses the EPS conditional mass function:UserWarning"
)
options_marked = [
    pytest.param(n, marks=_EPS_FILTER if n in _EPS_CONFIGS else ()) for n in options
]
options_pt = list(prd.OPTIONS_PT.keys())

# Power differences remain diagnostic. Global means and standard deviations
# enforce unit scales.
_POWER_REPORT_RTOL = 1e-4


def assert_physical_type(
    actual: un.Quantity, reference: un.Quantity, *, name: str = ""
) -> None:
    """Reject incompatible dimensions independently of numerical tolerances.

    Parameters
    ----------
    actual, reference
        Typed physical values to compare. Scaled representations of the same
        dimensions are accepted; global physical equivalencies are not applied.
    name
        Field name included in an incompatible-dimensions error.
    """
    if not isinstance(actual, un.Quantity) or not isinstance(reference, un.Quantity):
        raise TypeError("Both actual and reference must be Astropy Quantity objects.")
    if not actual.unit.is_equivalent(reference.unit, equivalencies=None):
        raise un.UnitConversionError(
            f"{name}: incompatible physical dimensions: {actual.unit} and {reference.unit}"
        )


def assert_quantity_close(
    actual: un.Quantity,
    reference: un.Quantity,
    *,
    rtol: float,
    atol: un.Quantity | None = None,
    name: str = "",
) -> None:
    """Assert physical agreement without broadcasting or accepting untyped data."""
    assert_physical_type(actual, reference, name=name)
    assert actual.shape == reference.shape, f"{name}: reference shape mismatch"
    assert np.all(np.isfinite(actual)), f"{name}: nonfinite simulation values"
    assert np.all(np.isfinite(reference)), f"{name}: nonfinite reference values"
    assert_quantity_allclose(
        actual, reference, rtol=rtol, atol=atol, equal_nan=False, err_msg=name
    )


def _record_mismatch(request, test, truth, inputs, abs_tol, rel_tol, name):
    """Record numerical differences between valid spectra for the summary and plots."""
    # Invalid spectra must fail before numerical differences become diagnostics.
    assert_physical_type(test, truth, name=name)
    assert test.shape == truth.shape, f"{name}: reference shape mismatch"
    assert np.all(np.isfinite(test)), f"{name}: nonfinite simulation values"
    assert np.all(np.isfinite(truth)), f"{name}: nonfinite reference values"
    try:
        assert_quantity_close(
            test, truth, rtol=rel_tol, atol=abs_tol * truth.unit, name=name
        )
    except AssertionError as error:
        stats = prd.failure_stats(
            test.to_value(truth.unit), truth.value, inputs, abs_tol, rel_tol, name
        )
        summary, message = (
            stats if stats is not None else (f"{name}: physical mismatch", str(error))
        )
    else:
        return False
    request.node.user_properties.append(("reference_mismatch", message))
    request.node.user_properties.append(("reference_mismatch_summary", summary))
    print(message)
    return True


def _check_power_spectra(
    request: pytest.FixtureRequest,
    test_powers: dict[str, un.Quantity],
    true_powers: dict[str, un.Quantity],
    k_values: np.ndarray,
) -> bool:
    """Report power differences while validating dimensions, values, and bins."""
    assert k_values.ndim == 1, "k: expected a one-dimensional wavenumber axis"
    assert k_values.size > 0, "k: expected a nonempty wavenumber axis"
    reported = False
    for name, truth in sorted(true_powers.items()):
        assert truth.shape == k_values.shape, (
            f"{name}: reference power shape {truth.shape} "
            f"does not match k shape {k_values.shape}"
        )
        reported |= _record_mismatch(
            request, test_powers[name], truth, [k_values], 0, _POWER_REPORT_RTOL, name
        )
    return reported


@pytest.mark.parametrize("name", options_marked)
def test_power_spectra_coeval(request, name, module_direc, plt):
    redshift, kwargs = prd.OPTIONS_TESTRUNS[name]
    print(f"Options used for the test {name} at z={redshift}: ", kwargs)

    # First get pre-made data
    inputs = prd.get_all_options_struct(redshift, **kwargs)["inputs"]
    expected_fields = prd.get_power_fields(inputs, kind="coeval")
    expected_globals = prd.get_global_fields(inputs, kind="coeval")
    true_powers = {}
    true_global = {}
    with h5py.File(prd.get_filename("power_spectra", name), "r") as fl:
        assert "coeval" in fl, f"Missing reference group coeval in {fl.filename}"
        assert_reference_fields(
            fl["coeval"],
            {"k"}
            | {f"power_{key}" for key in expected_fields}
            | {f"global_{key}" for key in expected_globals},
        )
        true_k = read_quantity(fl["coeval"]["k"])
        for key, value in fl["coeval"].items():
            if key.startswith("power_"):
                fieldname = "_".join(key.split("_")[1:])
                true_powers[fieldname] = read_quantity(value)
                print(f"{key} --> {fieldname} loaded")
            elif key.startswith("global_"):
                fieldname = key.removeprefix("global_")
                true_global[fieldname] = read_quantity(value)

    # Now compute the Coeval object
    test_k, test_powers, cv = prd.produce_coeval_power_spectra(
        redshift, cache=OutputCache(module_direc), **kwargs
    )

    assert isinstance(cv, Coeval)
    assert set(test_powers) == expected_fields, (
        "Simulated power fields differ from the configuration."
    )
    assert np.all(np.isfinite(cv.brightness_temp))

    assert_quantity_close(test_k, true_k, rtol=1e-5, atol=1e-8 * true_k.unit, name="k")

    test_global = prd.coeval_global_quantities(cv)
    assert set(test_global) == expected_globals
    for key, value in true_global.items():
        assert_quantity_close(test_global[key], value, rtol=1e-3, name=key)

    reported = _check_power_spectra(
        request, test_powers, true_powers, test_k.to_value(true_k.unit)
    )

    if plt == mpl.pyplot and reported:
        make_coeval_comparison_plot(true_k, test_k, true_powers, test_powers, plt)


@pytest.mark.parametrize("name", options_marked)
def test_power_spectra_lightcone(request, name, module_direc, plt, benchmark):
    redshift, kwargs = prd.OPTIONS_TESTRUNS[name]
    print(f"Options used for the test {name} at z={redshift}: ", kwargs)

    # First get pre-made data
    inputs = prd.get_all_options_struct(redshift, lc=True, **kwargs)["inputs"]
    expected_fields = prd.get_power_fields(inputs, kind="lightcone")
    expected_globals = prd.get_global_fields(inputs, kind="lightcone")
    with h5py.File(prd.get_filename("power_spectra", name), "r") as fl:
        assert "lightcone" in fl, f"Missing reference group lightcone in {fl.filename}"
        assert_reference_fields(
            fl["lightcone"],
            {"k"}
            | {f"power_{key}" for key in expected_fields}
            | {f"global_{key}" for key in expected_globals},
        )
        true_powers = {}
        true_global = {}
        true_k = read_quantity(fl["lightcone"]["k"])
        for key in fl["lightcone"]:
            fieldname = "_".join(key.split("_")[1:])
            if key.startswith("power_"):
                true_powers[fieldname] = read_quantity(fl["lightcone"][key])
            elif key.startswith("global_"):
                true_global[fieldname] = read_quantity(fl["lightcone"][key])

    # Now compute the lightcone
    test_k, test_powers, lc = benchmark.pedantic(
        prd.produce_lc_power_spectra,
        kwargs=dict(redshift=redshift, cache=OutputCache(module_direc), **kwargs),
        iterations=1,  # these tests can be slow
        rounds=1,
    )

    if lc.inputs.matter_options.POWER_SPECTRUM == "CLASS":
        with h5py.File(prd.get_filename("power_spectra", name), "r") as fl:
            x_values = fl["cosmo_tables"]["transfer_density"]["x_values"]
            y_values = fl["cosmo_tables"]["transfer_density"]["y_values"]
            transfer_density = Table1D(
                size=x_values.size, x_values=x_values, y_values=y_values
            )
        assert transfer_density.x_values.size == transfer_density.y_values.size
        np.testing.assert_allclose(
            transfer_density.x_values,
            lc.inputs.cosmo_tables.transfer_density.x_values,
            atol=0,
            rtol=1e-3,
        )
        np.testing.assert_allclose(
            transfer_density.y_values,
            lc.inputs.cosmo_tables.transfer_density.y_values,
            atol=0,
            rtol=5e-3,
        )

    assert isinstance(lc, LightCone)
    assert set(test_powers) == expected_fields, (
        "Simulated power fields differ from the configuration."
    )
    assert np.all(np.isfinite(lc.lightcones["brightness_temp"]))

    test_global = prd.lightcone_global_quantities(lc)
    assert set(test_global) == expected_globals
    assert_quantity_close(test_k, true_k, rtol=1e-5, atol=1e-8 * true_k.unit, name="k")

    reported = _check_power_spectra(
        request, test_powers, true_powers, test_k.to_value(true_k.unit)
    )

    if plt == mpl.pyplot and reported:
        make_lightcone_comparison_plot(
            true_k,
            test_k,
            lc.inputs.node_redshifts,
            true_powers,
            true_global,
            test_powers,
            test_global,
            plt,
        )

    # For globals, we should assert that they are close
    for key, value in true_global.items():
        assert_quantity_close(test_global[key], value, rtol=1e-3, name=key)


plot_ylab = {
    "density": r"$\delta$",
    "lowres_density": r"$\delta_{IC}$",
    "lowres_vx_2LPT": r"$v_x$ IC 2LPT",
    "lowres_vx": r"$v_x$ IC",
    "velocity_z": r"$v_z$",
    "spin_temperature": r"$T_S$",
    "xray_ionised_fraction": r"$x_{e}$",
    "J_21_LW": r"$J_{21,LW}$",
    "kinetic_temp_neutral": r"$T_{K,HI}$",
    "ionisation_rate_G12": r"$\Gamma_{12}$",
    "cumulative_recombinations": r"$N_{rec}$",
    "neutral_fraction": r"$x_{HI}$",
    "z_reion": r"$z_{re}$",
    "brightness_temp": r"$dT_b$",
}


def make_lightcone_comparison_plot(
    true_k, k, z, true_powers, true_global, test_powers, test_global, plt
):
    n = len(true_global) + len(true_powers)
    _fig, ax = plt.subplots(
        2,
        n,
        figsize=(4 * n, 6),
        sharex="col",
    )

    for i, (key, val) in enumerate(test_powers.items()):
        make_comparison_plot(
            true_k,
            k,
            true_powers[key],
            val,
            ax[:, i],
            xlab="k",
            ylab=f"{plot_ylab[key]} Power",
            make_lower_ylab=i == 0,
        )

    for j, (key, val) in enumerate(test_global.items(), start=i + 1):
        make_comparison_plot(
            z,
            z,
            true_global[key],
            val,
            ax[:, j],
            xlab="z",
            ylab=f"{plot_ylab[key]}",
            logx=False,
            logy=False,
            make_lower_ylab=False,
        )


def make_coeval_comparison_plot(true_k, k, true_powers, test_powers, plt):
    _fig, ax = plt.subplots(
        2,
        len(true_powers),
        figsize=(4 * len(true_powers), 6),
        sharex=True,
    )

    for i, (key, val) in enumerate(test_powers.items()):
        make_comparison_plot(
            true_k,
            k,
            true_powers[key],
            val,
            ax[:, i],
            xlab="k",
            ylab=f"{plot_ylab[key]} Power",
            make_lower_ylab=i == 0,
        )


def make_comparison_plot(
    xtrue,
    x,
    true,
    test,
    ax,
    logx=True,
    logy=True,
    xlab=None,
    ylab=None,
    make_lower_ylab=True,
):
    if isinstance(true, un.Quantity):
        ylab = f"{ylab} [{true.unit}]"
        test = test.to_value(true.unit)
        true = true.value
    if isinstance(xtrue, un.Quantity):
        xlab = f"{xlab} [{xtrue.unit}]"
        x = x.to_value(xtrue.unit)
        xtrue = xtrue.value
    ax[0].plot(xtrue, true, label="True")
    ax[0].plot(x, test, label="Test")
    if logx:
        ax[0].set_xscale("log")
    # Fields a config doesn't evolve (e.g. ionisation_rate_G12) have zero power,
    # which can't be log-scaled.
    if logy and (np.any(true > 0) or np.any(test > 0)):
        ax[0].set_yscale("log")
    if xlab:
        ax[1].set_xlabel(xlab)
    if ylab:
        ax[0].set_title(ylab)

    ax[0].legend()

    ax[1].plot(
        x,
        np.divide(
            test - true,
            true,
            out=np.full_like(test, np.nan, dtype=float),
            where=true != 0,
        ),
    )

    if make_lower_ylab:
        ax[1].set_ylabel("Fractional Difference")


@pytest.mark.parametrize("name", options_pt)
def test_perturb_field_data(name):
    redshift, kwargs = prd.OPTIONS_PT[name]
    print("Options used for the test: ", kwargs)

    # First get pre-made data
    with h5py.File(prd.get_filename("perturb_field_data", name), "r") as f:
        power_dens = read_quantity(f["power_dens"])
        power_vel = read_quantity(f["power_vel"])
        pdf_dens = read_quantity(f["pdf_dens"])
        pdf_vel = read_quantity(f["pdf_vel"])
        axes = {
            key: read_quantity(f[key]) for key in ("k_dens", "k_vel", "x_dens", "x_vel")
        }

    (
        k_dens,
        p_dens,
        k_vel,
        p_vel,
        x_dens,
        y_dens,
        x_vel,
        y_vel,
        _ic,
    ) = prd.produce_perturb_field_data(redshift, **kwargs)

    for dataset_name, actual, reference in (
        ("power_dens", p_dens, power_dens),
        ("power_vel", p_vel, power_vel),
        ("pdf_dens", y_dens, pdf_dens),
        ("pdf_vel", y_vel, pdf_vel),
    ):
        assert_quantity_close(
            actual, reference, rtol=1e-3, atol=5e-3 * reference.unit, name=dataset_name
        )
    for dataset_name, actual in (
        ("k_dens", k_dens),
        ("k_vel", k_vel),
        ("x_dens", x_dens),
        ("x_vel", x_vel),
    ):
        reference = axes[dataset_name]
        assert_quantity_close(
            actual, reference, rtol=1e-5, atol=1e-8 * reference.unit, name=dataset_name
        )
