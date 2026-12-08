"""Test exceptions raised in the C backend."""

import numpy as np
import py21cmfast.c_21cmfast as lib
import pytest

from py21cmfast.wrapper import photoncons
from py21cmfast.wrapper.exceptions import (
    GSLERROR,
    PHOTONCONSERROR,
    GSLError,
    PhotonConsError,
    _process_exitcode,
)


@pytest.mark.parametrize("subfunc", [True, False])
def test_basic(subfunc):
    status = lib.SomethingThatCatches(subfunc)
    assert status == PHOTONCONSERROR


@pytest.mark.parametrize("subfunc", [True, False])
def test_simple(subfunc):
    answer = np.array([0], dtype="f8")

    status = lib.FunctionThatCatches(subfunc, False, answer)
    with pytest.raises(PhotonConsError):
        _process_exitcode(
            status,
            lib.FunctionThatCatches,
            (subfunc, False, answer),
        )


def test_pass():
    answer = np.array([0], dtype="f8")
    lib.FunctionThatCatches(True, True, answer)
    assert answer == 5.0


def test_failing_c_call_raises_mapped_exception(monkeypatch):
    """The Python wrapper raises the py21cmfast exception for a C status code.

    The binding returns the status code of PhotonCons_Calibration as CFFI did, rather
    than raising a bare RuntimeError for it.
    """
    monkeypatch.setattr(
        photoncons.lib, "PhotonCons_Calibration", lambda z, nf: GSLERROR
    )
    with pytest.raises(GSLError):
        photoncons._calibrate_photon_conservation_correction(
            redshifts_estimate=[6.0, 7.0], nf_estimate=[0.5, 0.9]
        )
