"""Tests of the nanobind helpers in py21cmfast.wrapper._utils."""

import numpy as np
import py21cmfast.c_21cmfast as lib
import pytest

from py21cmfast.wrapper._utils import _nanobind_initialise_return_value


def test_initialise_wrapped_class():
    """A wrapped struct in a nanobind signature gives a new instance of that struct."""
    out = _nanobind_initialise_return_value("py21cmfast.c_21cmfast.SimulationOptions")
    assert isinstance(out, lib.SimulationOptions)


def test_initialise_array():
    """An ndarray in a nanobind signature gives a zeroed array of its dtype and the given shape."""
    # The form nanobind writes in this module's signatures, e.g. "ndarray[dtype=float32]".
    out = _nanobind_initialise_return_value("ndarray[dtype=float32]", out_shape=(3, 2))
    assert out.dtype == np.float32
    assert out.shape == (3, 2)
    assert not out.any()


def test_initialise_unsupported_type():
    """A plain scalar type cannot be initialised as an output argument."""
    with pytest.raises(ValueError, match="not a pointer, array or class"):
        _nanobind_initialise_return_value("int")
