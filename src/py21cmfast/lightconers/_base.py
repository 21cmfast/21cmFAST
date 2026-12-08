"""Code shared by the lightconers of 21cmFAST."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
from astropy.units import Mpc

from .protocol import LightconeContext, Snapshot

if TYPE_CHECKING:
    from ..wrapper.inputs import InputParameters, SimulationOptions


def redshift_interpolation(
    dc: float,
    coeval_a: np.ndarray,
    coeval_b: np.ndarray,
    dc_a: float,
    dc_b: float,
    kind: str = "mean",
) -> np.ndarray:
    """Interpolate two boxes of a field linearly in comoving distance.

    Parameters
    ----------
    dc
        The comoving distance to interpolate to.
    coeval_a, coeval_b
        The field at the two distances. They must have the same shape.
    dc_a, dc_b
        The comoving distances of the two boxes, in the same units as ``dc``.
    kind
        Either "mean", for the linear interpolation, or "mean_max", which is the
        same, except where the two boxes have opposite signs, where the larger of
        the two values is taken. This is meant for fields like ``z_reion`` in which
        a negative value means "not yet".

    Returns
    -------
    np.ndarray
        The interpolated field.
    """
    if coeval_a.shape != coeval_b.shape:
        raise ValueError("coeval_a and coeval_b must have the same shape")

    out = (np.abs(dc_b - dc) * coeval_a + np.abs(dc_a - dc) * coeval_b) / np.abs(
        dc_a - dc_b
    )

    if kind == "mean_max":
        flag = coeval_a * coeval_b < 0
        out[flag] = np.maximum(coeval_a, coeval_b)[flag]
    elif kind != "mean":
        raise ValueError("kind must be 'mean' or 'mean_max'")

    return out


def slices_between(
    slice_distances: np.ndarray, d_a: float, d_b: float
) -> np.ndarray[int]:
    """Return the indices of the slices that lie between two distances.

    A slice at the smaller of the two distances is included, one at the larger is
    not, so that every slice belongs to one pair of consecutive snapshots.
    """
    dmin, dmax = min(d_a, d_b), max(d_a, d_b)
    # At the lower redshift, we include some tolerance. This is because the very
    # last slice (lowest redshift) may correspond *exactly* to the lowest coeval
    # box, and due to rounding error in the `z_at_value` call, they might be
    # slightly off.
    return np.nonzero(
        (slice_distances >= dmin * (1 - 1e-6)) & (slice_distances < dmax)
    )[0]


class CoevalSnapshot:
    """The fields of a coeval box, as a :class:`~.protocol.Snapshot`.

    Parameters
    ----------
    coeval
        An object with the attribute ``redshift``, and with each field as an
        attribute, such as a :class:`~py21cmfast.Coeval`.

    Notes
    -----
    A field is only got from the coeval box when it is first asked for (which may
    read it from disk), and a reference to it is kept, so that it remains available
    after the memory of the coeval box is released.
    """

    def __init__(self, coeval: Any):
        self.coeval = coeval
        self.redshift = float(coeval.redshift)
        self._boxes = {}

    def __getitem__(self, field: str) -> np.ndarray:
        """Return the box of a field."""
        if field not in self._boxes:
            try:
                self._boxes[field] = getattr(self.coeval, field)
            except AttributeError as e:
                raise KeyError(
                    f"The field '{field}' is not available at z={self.redshift}"
                ) from e
        return self._boxes[field]


class _SnapshotAsCoeval:
    """A snapshot that looks like a Coeval, for lightconers written for v4.3."""

    def __init__(
        self,
        snapshot: Snapshot,
        simulation_options: Any,
        cosmo_params: Any,
    ):
        self._snapshot = snapshot
        self.redshift = snapshot.redshift
        self.simulation_options = simulation_options
        self.cosmo_params = cosmo_params

    def __getattr__(self, name: str) -> np.ndarray:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._snapshot[name]
        except KeyError as e:
            raise AttributeError(name) from e


def box_shape_of(simulation_options: SimulationOptions) -> tuple[int, int, int]:
    """Return the shape of the (low-resolution) coeval boxes of a simulation."""
    n = int(simulation_options.HII_DIM)
    factor = getattr(simulation_options, "NON_CUBIC_FACTOR", 1.0)
    return (n, n, round(factor * n))


def context_from_inputs(
    inputs: InputParameters, node_redshifts: tuple[float, ...] | None = None
) -> LightconeContext:
    """Return what a lightconer is told about a simulation with these inputs.

    Parameters
    ----------
    inputs
        The input parameters of the simulation.
    node_redshifts
        The redshifts of the snapshots that will be passed to the lightconer, if
        they are not ``inputs.node_redshifts``.
    """
    if node_redshifts is None:
        node_redshifts = inputs.node_redshifts
    return LightconeContext(
        cosmo=inputs.cosmo_params.cosmo,
        box_shape=box_shape_of(inputs.simulation_options),
        cell_size=inputs.simulation_options.cell_size,
        node_redshifts=node_redshifts,
    )


def _options_from_context(context: LightconeContext) -> SimpleNamespace:
    """Return the parts of a SimulationOptions that a v4.3 lightconer may use."""
    n = context.box_shape[0]
    return SimpleNamespace(
        HII_DIM=n,
        BOX_LEN=(n * context.cell_size).to_value(Mpc),
        NON_CUBIC_FACTOR=context.box_shape[2] / n,
        cell_size=context.cell_size,
    )


__all__ = [
    "CoevalSnapshot",
    "context_from_inputs",
    "redshift_interpolation",
    "slices_between",
]
