"""Classes that make lightcones from the coeval boxes of a simulation.

What :func:`~py21cmfast.run_lightcone` will expect of the object that makes the
lightcone is defined in :mod:`~py21cmfast.lightconers.protocol`
(:class:`LightconerProtocol`).
"""

from ._base import (
    CoevalSnapshot,
    context_from_inputs,
    redshift_interpolation,
    slices_between,
)
from ._legacy import (
    AngularLightconer,
    Lightconer,
    RectilinearLightconer,
)
from ._prepare import prepare_lightconer
from .protocol import (
    Chunk,
    LightconeContext,
    LightconerProtocol,
    LightconeSession,
    Snapshot,
)

__all__ = [
    "AngularLightconer",
    "Chunk",
    "CoevalSnapshot",
    "LightconeContext",
    "LightconeSession",
    "Lightconer",
    "LightconerProtocol",
    "RectilinearLightconer",
    "Snapshot",
    "context_from_inputs",
    "prepare_lightconer",
    "redshift_interpolation",
    "slices_between",
]

# The classes are part of this package, wherever in it they are defined. Their full
# name is also recorded in files (by tuesday), so it should not change.
for _cls in (Lightconer, RectilinearLightconer, AngularLightconer):
    _cls.__module__ = __name__
del _cls
