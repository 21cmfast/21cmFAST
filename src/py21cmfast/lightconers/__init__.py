"""Classes that create lightcone slices from Coeval objects."""

from ._legacy import (
    AngularLightconer,
    Lightconer,
    RectilinearLightconer,
)

__all__ = [
    "AngularLightconer",
    "Lightconer",
    "RectilinearLightconer",
]

# The classes are part of this package, wherever in it they are defined. Their full
# name is also recorded in files (by tuesday), so it should not change.
for _cls in (Lightconer, RectilinearLightconer, AngularLightconer):
    _cls.__module__ = __name__
del _cls
