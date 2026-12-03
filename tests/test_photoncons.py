"""Tests of photon conservation in 21cmFAST."""

import logging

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


def test_calibration_gives_c_one_neutral_fraction_per_redshift(
    tiny_inputs, tiny_ics, mocker
):
    """The calibration hands C the neutral fractions it computed, one per redshift.

    The calibration loop ends with one more redshift than neutral fractions. C must
    neither read past the end of the neutral-fraction array nor be given an invented
    value to fill the gap: an invented neutral fraction of exactly 1 makes ``1 - nf``
    zero and divides by zero in ``photoncons_alpha`` and ``photoncons_fesc``.
    """
    from py21cmfast.drivers import single_field
    from py21cmfast.wrapper import photoncons

    calibrate = mocker.spy(photoncons, "_calibrate_photon_conservation_correction")
    boxes = mocker.spy(single_field, "compute_ionization_field")

    p21c.setup_photon_cons(initial_conditions=tiny_ics, inputs=tiny_inputs)

    redshifts = calibrate.call_args.kwargs["redshifts_estimate"]
    neutral_fractions = calibrate.call_args.kwargs["nf_estimate"]
    computed = [np.mean(box.get("neutral_fraction")) for box in boxes.spy_return_list]

    assert len(redshifts) == len(neutral_fractions) == len(computed)
    np.testing.assert_array_equal(neutral_fractions, computed[::-1])
    assert np.all(np.diff(redshifts) > 0)


def test_photoncons_setup_logs_no_errors(tiny_inputs, tiny_ics, caplog):
    """A successful photon-conservation set-up logs nothing at ERROR level.

    Bindings that returned None in place of the C status code made the status check
    log "Error code None" as an error on every run.
    """
    inputs = tiny_inputs.evolve_input_structs(PHOTON_CONS_TYPE="alpha-photoncons")
    with caplog.at_level(logging.ERROR):
        p21c.setup_photon_cons(initial_conditions=tiny_ics, inputs=inputs)
    assert not [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
