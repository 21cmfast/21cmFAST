"""Tests of the lightconer protocol, and of the lightcone driver's use of it.

The lightconers defined here are written against the protocol only (they do not
inherit from anything in 21cmFAST), to check that the driver assumes nothing more.
"""

import dataclasses
from collections import deque

import numpy as np
import pytest
from astropy import units as un
from astropy.cosmology import FLRW

import py21cmfast as p21c
from py21cmfast import lightconers as lcn
from py21cmfast.lightconers import (
    Chunk,
    CoevalSnapshot,
    Snapshot,
    prepare_lightconer,
)


# ======================================================================================
# A lightconer that needs more than two snapshots
# ======================================================================================
@dataclasses.dataclass(frozen=True)
class QuadraticLightconer:
    """A rectilinear lightconer that interpolates quadratically in distance.

    Each slice is made from *three* consecutive snapshots, so the slices between two
    snapshots can only be made when the next one arrives (or at the end of the run).
    Each slice is returned in two parts, to check that the driver does not assume
    that a chunk is a whole slice.
    """

    lc_distances: un.Quantity
    cosmo: FLRW
    quantities: tuple[str, ...] = ("brightness_temp",)
    #: How each slice is split in two chunks: by "rows" (slices), or by a "mask".
    split: str = "rows"

    def evolve(self, **changes):
        """Return a copy with some attributes changed."""
        return dataclasses.replace(self, **changes)

    def required_fields(self):
        """Return the fields the quantities are made from."""
        return tuple(
            "velocity_z" if q == "los_velocity" else q for q in self.quantities
        )

    def start(self, context):
        """Start a run."""
        return QuadraticSession(self, context)


class QuadraticSession:
    """The making of a lightcone by a :class:`QuadraticLightconer`."""

    # After snapshot k, the slices between snapshots k-1 and k are still to be made,
    # from snapshots k-1, k and k+1: a new session needs the last two to carry on.
    resume_depth = 2

    def __init__(self, lightconer, context):
        self.lightconer = lightconer
        self.context = context
        self.shape = (*context.box_shape[:2], len(lightconer.lc_distances))
        self.distances = lightconer.lc_distances.to_value(un.Mpc)
        # The last three snapshots: (distance, {field: box}).
        self.history = deque(maxlen=3)
        self.n_ingested = 0

    def ingest(self, snapshot):
        """Make the slices between the two snapshots before this one."""
        self.n_ingested += 1
        distance = self.context.cosmo.comoving_distance(snapshot.redshift)
        # Get the boxes now: the driver may release the simulation's memory later.
        boxes = {f: snapshot[f] for f in self.lightconer.required_fields()}
        self.history.append((distance.to_value(un.Mpc), boxes))
        if len(self.history) == 3:
            # The slices between the two older snapshots.
            yield from self._make(self.history[1][0], self.history[0][0])

    def finish(self):
        """Make the slices between the last two snapshots."""
        if len(self.history) >= 2:
            yield from self._make(self.history[-1][0], self.history[-2][0])

    def _make(self, dmin, dmax):
        nodes = np.array([d for d, _ in self.history])
        index = np.nonzero(
            (self.distances >= dmin * (1 - 1e-6)) & (self.distances < dmax)
        )[0]
        for i in index:
            d = self.distances[i]
            # Lagrange weights of the snapshots, at the distance of the slice.
            weights = [
                np.prod([(d - m) / (n - m) for m in nodes if m != n]) for n in nodes
            ]
            for quantity, field in zip(
                self.lightconer.quantities,
                self.lightconer.required_fields(),
                strict=True,
            ):
                values = sum(
                    w * boxes[field].take(i, axis=2, mode="wrap")
                    for w, (_, boxes) in zip(weights, self.history, strict=True)
                )
                if self.lightconer.split == "rows":
                    yield Chunk(quantity, (slice(0, None, 2), ..., int(i)), values[::2])
                    yield Chunk(
                        quantity, (slice(1, None, 2), ..., int(i)), values[1::2]
                    )
                else:
                    mask = np.zeros(values.shape, dtype=bool)
                    mask[::2, 1::3] = True
                    yield Chunk(quantity, (mask, int(i)), values[mask])
                    yield Chunk(quantity, (~mask, int(i)), values[~mask])


def test_evolve_and_required_fields(rectlcn):
    more = rectlcn.evolve(quantities=("density", "los_velocity"))
    assert more.quantities == ("density", "los_velocity")
    assert more.required_fields() == ("density", "velocity_z")
    assert rectlcn.quantities == ("brightness_temp",)

    longer = rectlcn.evolve(lc_distances=np.linspace(4000, 5000, 11) * un.Mpc)
    assert len(longer.lc_distances) == 11
    # The redshifts follow the distances.
    assert len(longer.lc_redshifts) == 11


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
# The driver
# ======================================================================================
@pytest.fixture(scope="module")
def quad_lcn(rectlcn):
    return QuadraticLightconer(lc_distances=rectlcn.lc_distances, cosmo=rectlcn.cosmo)


# ======================================================================================
# What the driver does to a lightconer before a run
# ======================================================================================
def test_prepare_lightconer_adds_quantities(
    quad_lcn, default_input_struct_lc, default_input_struct_ts, lightcone_min_redshift
):
    same = prepare_lightconer(
        quad_lcn,
        inputs=default_input_struct_lc,
        include_dvdr_in_tau21=False,
        apply_rsds=False,
    )
    assert same is quad_lcn

    with_velocity = prepare_lightconer(
        quad_lcn,
        inputs=default_input_struct_lc,
        include_dvdr_in_tau21=True,
        apply_rsds=False,
    )
    assert with_velocity.quantities == ("brightness_temp", "los_velocity")
    assert len(with_velocity.lc_distances) == len(quad_lcn.lc_distances)

    inputs_ts = default_input_struct_ts.clone(
        node_redshifts=default_input_struct_lc.node_redshifts
    )
    with_tau = prepare_lightconer(
        quad_lcn, inputs=inputs_ts, include_dvdr_in_tau21=True, apply_rsds=False
    )
    assert with_tau.quantities == ("brightness_temp", "tau_21", "los_velocity")


def test_prepare_lightconer_checks(quad_lcn, default_input_struct_lc):
    kw = {"include_dvdr_in_tau21": False, "apply_rsds": False}
    with pytest.raises(ValueError, match="no node_redshifts"):
        prepare_lightconer(
            quad_lcn, inputs=default_input_struct_lc.clone(node_redshifts=()), **kw
        )

    other_cosmo = quad_lcn.evolve(cosmo=quad_lcn.cosmo.clone(H0=60))
    with pytest.raises(ValueError, match="The cosmology used to construct"):
        prepare_lightconer(other_cosmo, inputs=default_input_struct_lc, **kw)

    too_far = quad_lcn.evolve(lc_distances=quad_lcn.lc_distances * 1.5)
    with pytest.raises(ValueError, match="The lightcone redshifts are not compatible"):
        prepare_lightconer(too_far, inputs=default_input_struct_lc, **kw)


def test_prepare_lightconer_extends_for_rsds(default_input_struct_lc):
    """With RSDs, the lightcone is extended on both sides (and trimmed afterwards)."""
    inputs = default_input_struct_lc
    cosmo = inputs.cosmo_params.cosmo
    # Leave room on both sides of the lightcone for the buffer.
    zs = sorted(inputs.node_redshifts)
    kw = {
        "min_redshift": zs[2],
        "max_redshift": zs[-3],
        "resolution": inputs.simulation_options.cell_size,
    }
    rect = p21c.RectilinearLightconer.between_redshifts(cosmo=cosmo, **kw)
    lcd = rect.lc_distances
    quad = QuadraticLightconer(lc_distances=lcd, cosmo=cosmo)

    out = {}
    for name, lightconer in (("rect", rect), ("quad", quad)):
        new = prepare_lightconer(
            lightconer, inputs=inputs, include_dvdr_in_tau21=False, apply_rsds=True
        )
        assert type(new) is type(lightconer)
        assert new.quantities == ("brightness_temp", "los_velocity")
        assert new.lc_distances.min() < lcd.min()
        assert new.lc_distances.max() > lcd.max()
        out[name] = new.lc_distances

    # A lightconer that does not say how its line-of-sight velocity compares to the
    # full velocity (los_velocity_rms_factor) gets the larger, safe, buffer.
    assert out["quad"].min() <= out["rect"].min()
    assert out["quad"].max() >= out["rect"].max()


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
