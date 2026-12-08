"""Tests of the lightconer protocol, and of the lightcone driver's use of it.

The lightconers defined here are written against the protocol only (they do not
inherit from anything in 21cmFAST), to check that the driver assumes nothing more.
"""

import numpy as np
import pytest

import py21cmfast as p21c
from py21cmfast import lightconers as lcn
from py21cmfast.lightconers import (
    CoevalSnapshot,
    Snapshot,
)


def test_coeval_snapshot():
    calls = []

    class FakeCoeval:
        redshift = 7.0

        def __getattr__(self, name):
            if name != "density":
                raise AttributeError(name)
            calls.append(name)
            return np.ones((2, 2, 2))

    snapshot = CoevalSnapshot(FakeCoeval())
    assert isinstance(snapshot, Snapshot)
    assert snapshot.redshift == 7.0
    assert not calls  # nothing is got before it is asked for
    assert snapshot["density"] is snapshot["density"]
    assert calls == ["density"]
    with pytest.raises(KeyError, match="'nope' is not available"):
        snapshot["nope"]


def test_non_cubic_box_shape():
    so = p21c.SimulationOptions(HII_DIM=10, DIM=20, BOX_LEN=20, NON_CUBIC_FACTOR=1.5)
    inputs = p21c.InputParameters(
        random_seed=1, simulation_options=so, node_redshifts=(8.0, 7.0)
    )
    assert lcn.context_from_inputs(inputs).box_shape == (10, 10, 15)


# ======================================================================================
# Smaller paths: errors, deprecated entry points and helpers
# ======================================================================================
def test_redshift_interpolation_mean_max():
    a, b = np.array([1.0, -1.0, 2.0]), np.array([3.0, 5.0, -2.0])
    np.testing.assert_allclose(lcn.redshift_interpolation(2, a, b, 1, 3), [2, 2, 0])
    # Where the two values have opposite signs, the larger is taken.
    np.testing.assert_allclose(
        lcn.redshift_interpolation(2, a, b, 1, 3, kind="mean_max"), [2, 5, 2]
    )
