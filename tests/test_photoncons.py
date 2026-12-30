"""Tests of photon conservation in 21cmFAST."""

import numpy as np
import pytest

import py21cmfast as p21c


@pytest.mark.parametrize(
    "model",
    [
        "no-photoncons",
        "z-photoncons",
        "alpha-photoncons",
        "f-photoncons",
    ],
)
def test_memory_accesss(model, tiny_inputs, tiny_ics):
    """Simply tests that no segfaults occur."""
    inputs = tiny_inputs.evolve_input_structs(PHOTON_CONS_TYPE=model)

    p21c.run_coeval(
        inputs=inputs, initial_conditions=tiny_ics, write=False, progressbar=True
    )


def test_alpha_photoncons_scan_varies_alpha(tiny_inputs, tiny_ics):
    """The ALPHA_ESC scan must actually reach the backend.

    ``photoncons_alpha`` builds an analytic reionization history for each of a range of
    ALPHA_ESC values and picks the one matching the calibration simulation. If those
    values never reach C, every history in the scan comes out identical and the
    correction is fitted to a degenerate set of curves.
    """
    inputs = tiny_inputs.evolve_input_structs(PHOTON_CONS_TYPE="alpha-photoncons")
    data = p21c.setup_photon_cons(initial_conditions=tiny_ics, inputs=inputs)

    q_alpha = data["Q_alpha"]
    assert not np.allclose(q_alpha, q_alpha[0])


def test_calibration_matches_direct_runs(tiny_inputs, tiny_ics, monkeypatch):
    """Each neutral fraction of the calibration must be stored with its own redshift."""
    from py21cmfast.wrapper import photoncons

    inputs = tiny_inputs.evolve_input_structs(PHOTON_CONS_TYPE="z-photoncons")
    calibration = {}

    def store(**kwargs):
        calibration.update(kwargs)
        return 0

    monkeypatch.setattr(photoncons, "_calibrate_photon_conservation_correction", store)
    photoncons.calibrate_photon_cons(inputs=inputs, initial_conditions=tiny_ics)

    z = calibration["redshifts_estimate"]
    nf = calibration["nf_estimate"]
    assert len(z) == len(nf) == calibration["NSpline"]
    assert np.all(np.diff(z) > 0)
    assert z.min() > inputs.astro_params.PHOTONCONS_CALIBRATION_END

    no_pc = tiny_inputs.evolve_input_structs(
        USE_TS_FLUCT=False, RECOMB_MODEL="none", PHOTON_CONS_TYPE="no-photoncons"
    )
    i = np.argmin(np.abs(nf - 0.5))
    pf = p21c.perturb_field(redshift=z[i], inputs=no_pc, initial_conditions=tiny_ics)
    ib = p21c.compute_ionization_field(
        inputs=no_pc, initial_conditions=tiny_ics, perturbed_field=pf
    )
    assert np.isclose(ib.neutral_fraction.mean(), nf[i], rtol=1e-4)


def test_z_photoncons_follows_analytic_history(tmp_path):
    """Global x_HI(z) with z-photoncons should track the analytic 1 - Q(z) curve."""
    redshifts = [10.0, 9.0, 8.5, 8.0, 7.5, 7.25, 7.0]
    inputs = p21c.InputParameters.from_template(
        "simple", random_seed=1
    ).evolve_input_structs(
        HII_DIM=35,
        DIM=70,
        BOX_LEN=70.0,
        N_THREADS=4,
        USE_TS_FLUCT=False,
        RECOMB_MODEL="none",
        USE_MCGS=False,
        USE_METALLICITY=False,
        PHOTON_CONS_TYPE="z-photoncons",
        PHOTONCONS_CALIBRATION_END=5.0,
    )
    coevals = p21c.run_coeval(
        inputs=inputs,
        out_redshifts=redshifts,
        cache=p21c.OutputCache(tmp_path),
        write=False,
        regenerate=True,
    )
    x_hi = np.array([c.neutral_fraction.mean() for c in coevals])
    pc_data = coevals[-1].photon_nonconservation_data
    analytic = 1.0 - np.clip(
        np.interp(redshifts, pc_data["z_analytic"], pc_data["Q_analytic"]), 0.0, 1.0
    )
    mask = (analytic > 0.3) & (analytic < 0.95)
    rms = np.sqrt(np.mean((x_hi[mask] - analytic[mask]) ** 2))
    assert rms < 0.015


def test_get_photoncons_dz(tiny_inputs, tiny_ics):
    """get_photoncons_dz should pass ZPRIME_STEP_FACTOR and return the adjusted z."""
    from py21cmfast.wrapper import photoncons

    inputs = tiny_inputs.evolve_input_structs(PHOTON_CONS_TYPE="z-photoncons")
    photoncons.setup_photon_cons(initial_conditions=tiny_ics, inputs=inputs)
    z_adj, z_stored, dz = photoncons.get_photoncons_dz(inputs=inputs, redshift=8.0)
    assert np.isclose(z_stored, 8.0, rtol=1e-6)
    assert np.isclose(z_adj, z_stored - dz, rtol=1e-6)
    assert np.isfinite(dz)
    assert dz > 0
    assert z_adj < z_stored


def test_photoncons_const_ion_eff(tiny_inputs, tmp_path):
    """Photon conservation calibration should accept SOURCE_MODEL='CONST-ION-EFF'."""
    inputs = tiny_inputs.evolve_input_structs(
        SOURCE_MODEL="CONST-ION-EFF",
        HMF="PS",
        PHOTON_CONS_TYPE="z-photoncons",
        USE_METALLICITY=False,
    )
    coeval = p21c.run_coeval(
        inputs=inputs,
        out_redshifts=[8.0],
        cache=p21c.OutputCache(tmp_path),
        write=False,
        regenerate=True,
    )[0]
    assert np.isfinite(coeval.neutral_fraction.mean())


def test_z_photoncons_incomplete_reionization(tiny_inputs, tiny_ics):
    """z-photoncons delta_z must stay finite and continuous if calibration x_HI > 0.3."""
    from py21cmfast.wrapper import photoncons

    inputs = tiny_inputs.evolve_input_structs(
        PHOTON_CONS_TYPE="z-photoncons",
        F_ESC10_ACG=-1.35,
        PHOTONCONS_CALIBRATION_END=6.0,
    )
    photoncons.setup_photon_cons(initial_conditions=tiny_ics, inputs=inputs)

    dzs = np.asarray(
        [
            float(photoncons.get_photoncons_dz(inputs=inputs, redshift=float(z))[2])
            for z in np.arange(8.0, 6.0, -0.15)
        ]
    )
    data = photoncons._get_photon_nonconservation_data()
    assert data["nf_calibration"].min() > 0.3
    assert np.all(np.isfinite(dzs))
    assert np.all(dzs > 0.1)
    assert np.max(np.abs(np.diff(dzs))) < 0.1


def test_recalibration_replaces_previous_state(tiny_inputs, tiny_ics):
    """A new calibration must replace any leftover photoncons splines in C."""
    from py21cmfast.c_21cmfast import lib

    from py21cmfast.wrapper import photoncons

    inputs_a = tiny_inputs.evolve_input_structs(
        PHOTON_CONS_TYPE="z-photoncons", F_ESC10_ACG=-1.35
    )
    inputs_b = tiny_inputs.evolve_input_structs(
        PHOTON_CONS_TYPE="z-photoncons", F_ESC10_ACG=-0.7
    )

    # Calibrate inputs_a and allocate its deltaz spline without freeing
    photoncons.setup_photon_cons(initial_conditions=tiny_ics, inputs=inputs_a)
    photoncons.get_photoncons_dz(inputs=inputs_a, redshift=8.0)

    # Recalibrate for inputs_b without freeing first
    photoncons.setup_photon_cons(initial_conditions=tiny_ics, inputs=inputs_b)
    _, _, dz_after = photoncons.get_photoncons_dz(inputs=inputs_b, redshift=8.0)

    # Compare against a clean calibration of inputs_b
    lib.FreePhotonConsMemory()
    photoncons.setup_photon_cons(initial_conditions=tiny_ics, inputs=inputs_b)
    _, _, dz_clean = photoncons.get_photoncons_dz(inputs=inputs_b, redshift=8.0)
    lib.FreePhotonConsMemory()

    assert np.isclose(dz_after, dz_clean, rtol=1e-5)


def test_calibrate_photon_cons_too_few_samples(tiny_inputs, tiny_ics):
    """Calibration with fewer than two redshift samples must raise ValueError."""
    from py21cmfast.wrapper import photoncons

    inputs = tiny_inputs.evolve_input_structs(
        PHOTON_CONS_TYPE="z-photoncons",
        PHOTONCONS_CALIBRATION_END=20.0,
    )
    with pytest.raises(ValueError, match="at least 2"):
        photoncons.calibrate_photon_cons(inputs=inputs, initial_conditions=tiny_ics)
