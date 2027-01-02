"""
Output class objects.

The classes provided by this module exist to simplify access to large datasets created within C.
Fundamentally, ownership of the data belongs to these classes, and the C functions merely accesses
this and fills it. The various boxes and lightcones associated with each output are available as
instance attributes. Along with the output data, each output object contains the various input
parameter objects necessary to define it.

.. warning:: These should not be instantiated or filled by the user, but always handled
             as output objects from the various functions contained here. Only the data
             within the objects should be accessed.
"""

from __future__ import annotations

import logging
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from enum import Enum
from functools import cache, cached_property, wraps
from typing import Any, ClassVar, Self, get_type_hints

import attrs
import deprecation
import numpy as np
from astropy import units as un
from astropy.cosmology import z_at_value
from bidict import bidict

from .._cfg import config
from ..c_21cmfast import lib
from .arrays import Array, expose_arrays
from .exceptions import _process_exitcode
from .inputs import (
    AstroOptions,
    AstroParams,
    CosmoParams,
    InputParameters,
    InputStruct,
    MatterOptions,
    SimulationOptions,
)
from .structs import StructWrapper

logger = logging.getLogger(__name__)

# Reuse composite units across output construction.
_IONISATION_RATE_UNIT = un.Unit(1e-12 / un.s)
_LW_INTENSITY_UNIT = un.Unit(1e-21 * un.erg / (un.s * un.cm**2 * un.Hz * un.sr))
_VELOCITY_UNIT = un.Mpc / un.s
_RELATIVE_VELOCITY_UNIT = un.km / un.s
_MASS_DENSITY_UNIT = un.M_sun / un.Mpc**3
_SFR_UNIT = un.M_sun / un.s
_SFR_DENSITY_UNIT = _SFR_UNIT / un.Mpc**3
_XRAY_LUMINOSITY_UNIT = un.Unit(1e38 * un.erg / un.s)
_XRAY_EMISSIVITY_UNIT = _XRAY_LUMINOSITY_UNIT / un.Mpc**3
_XRAY_IONIZATION_RATE_UNIT = un.s**-1
_XRAY_HEATING_RATE_UNIT = un.K / un.s
_HEATING_FREQ_INTEGRAL_UNIT = un.erg * un.cm**2 * un.Hz
_IONIZATION_FREQ_INTEGRAL_UNIT = un.cm**2 * un.Hz
_LYA_FREQ_INTEGRAL_UNIT = un.cm**3 / un.sr
_LYA_SPECTRUM_UNIT = un.Hz**-1
_LYA_NUMBER_INTENSITY_UNIT = un.cm**-2 * un.s**-1 * un.Hz**-1 * un.sr**-1

_ALL_OUTPUT_STRUCTS = {}


def _arrayfield(optional: bool = False, **kw):
    if optional:
        return attrs.field(
            default=None,
            validator=attrs.validators.optional(attrs.validators.instance_of(Array)),
            eq=False,
            type=Array,
        )
    else:
        return attrs.field(
            validator=attrs.validators.instance_of(Array),
            eq=False,
            type=Array,
        )


class _HashType(Enum):
    user_cosmo = 0
    zgrid = 1
    full = 2


@cache
def _struct_params(compute: callable) -> dict[str, type[OutputStruct]]:
    """Return the parameters of a ``compute`` method that are annotated as structs."""
    return {
        name: tp
        for name, tp in get_type_hints(compute).items()
        if isinstance(tp, type) and issubclass(tp, OutputStruct)
    }


def _require_struct_inputs(compute: callable) -> callable:
    """Wrap a ``compute`` method so that None for any OutputStruct input raises.

    Single-field functions accept None for boxes that are not needed when the output is
    read from the cache, or not needed for the given redshift and parameters (in which
    case they substitute a dummy). By the time ``compute`` is called, every struct input
    must be a real (or dummy) box: passing None to the C code is never valid.
    """

    @wraps(compute)
    def wrapper(self, *args, **kwargs):
        params = _struct_params(compute)
        if missing := [
            f"{k} ({params[k].__name__})"
            for k, v in kwargs.items()
            if v is None and k in params
        ]:
            raise ValueError(
                f"Cannot compute {self._name} at z={getattr(self, 'redshift', None)} "
                f"(Z_HEAT_MAX={self.inputs.simulation_options.Z_HEAT_MAX}): required "
                f"input(s) {', '.join(missing)} were None. Such boxes may only be "
                "omitted when the output is read from the cache, or when they are not "
                "needed for this redshift and set of parameters."
            )
        return compute(self, *args, **kwargs)

    return wrapper


@attrs.define(slots=False, kw_only=True)
class OutputStruct(ABC):
    """Base class for any class that wraps a C struct meant to be output from a C function."""

    _meta = False
    _c_compute_function = None
    _compat_hash = _HashType.full

    _TYPEMAP = bidict({"float32": "float *", "float64": "double *", "int32": "int *"})

    inputs: InputParameters = attrs.field(
        validator=attrs.validators.instance_of(InputParameters)
    )
    dummy: bool = attrs.field(default=False, converter=bool)
    initial: bool = attrs.field(default=False, converter=bool)

    @property
    def _name(self):
        """The name of the struct."""
        return self.__class__.__name__

    def __init_subclass__(cls):
        """Store subclasses for easy access, and guard their ``compute`` methods."""
        if not cls._meta:
            _ALL_OUTPUT_STRUCTS[cls.__name__] = cls

        if "compute" in cls.__dict__:
            cls.compute = _require_struct_inputs(cls.compute)

        return super().__init_subclass__()

    @property
    def simulation_options(self) -> SimulationOptions:
        """The SimulationOptions object for this output struct."""
        return self.inputs.simulation_options

    @property
    def matter_options(self) -> MatterOptions:
        """The SimulationOptions object for this output struct."""
        return self.inputs.matter_options

    @property
    def cosmo_params(self) -> CosmoParams:
        """The CosmoParams object for this output struct."""
        return self.inputs.cosmo_params

    @property
    def astro_params(self) -> AstroParams:
        """The AstroParams object for this output struct."""
        return self.inputs.astro_params

    @property
    def astro_options(self) -> AstroOptions:
        """The AstroOptions object for this output struct."""
        return self.inputs.astro_options

    def _inputs_compatible_with(self, other: OutputStruct | InputParameters) -> bool:
        """Check whether this objects' inputs are compatible with another object's.

        This check is sensitive to the fact that the other object may be at a different
        level of the simulation heirarchy, and therefore may be compatible even if the
        params are different. As long as they are the same at the level higher than the
        minimum level of the simulation, they are considered compatible.
        """
        if not isinstance(other, OutputStruct | InputParameters):
            return False

        if isinstance(other, InputParameters):
            # Compare at the level required by this object only
            return getattr(self.inputs, f"_{self._compat_hash.name}_hash") == getattr(
                other, f"_{self._compat_hash.name}_hash"
            )

        min_req = min(self._compat_hash.value, other._compat_hash.value)
        min_req = _HashType(min_req)

        return getattr(self.inputs, f"_{min_req.name}_hash") == getattr(
            other.inputs, f"_{min_req.name}_hash"
        )

    #: Public names of this class's Array fields, filled in by `expose_arrays`.
    #: ClassVar, so that attrs treats it as a plain class attribute rather than a field.
    _array_field_names: ClassVar[tuple[str, ...]] = ()

    @property
    def arrays(self) -> dict[str, Array]:
        """A dictionary of Array objects whose memory is shared between this object and the C backend.

        This is the handle for anything to do with an array's *memory* - its state,
        its cache backend, and the functional transitions between them. Reading the
        attribute of the same name off this object gives you the array's *data*, as a
        plain numpy array.
        """
        out = {}
        for name in self._array_field_names:
            array = getattr(self, f"_{name}")
            if array is not None:
                out[name] = array
        return out

    @cached_property
    def _struct(self) -> StructWrapper:
        """The python-wrapped struct associated with this input object."""
        return StructWrapper(self._name)

    @cached_property
    def _cstruct(self) -> StructWrapper:
        """The object pointing to the memory accessed by C-code for this struct."""
        return self._struct.cstruct

    def _init_arrays(self):
        if self.dummy:
            return

        for k, array in self.arrays.items():
            # Don't initialize C-based pointers or already-inited stuff, or stuff
            # that's computed on disk (if it's on disk, accessing the array should
            # just give the computed version, which is what we would want, not a
            # zero-inited array).
            if array.state.c_memory or array.state.initialized or array.state.on_disk:
                continue

            setattr(self, k, array.initialize())

    @property
    def random_seed(self) -> int:
        """The random seed for this particular instance."""
        return self.inputs.random_seed

    def push_to_backend(self):
        """Push the current state of the object with the underlying C-struct.

        This will link any memory initialized by numpy in this object with the underlying
        C-struct, and also update the C struct with any values in the python object.
        """
        # Initialize all uninitialized arrays.
        self._init_arrays()
        for name, array in self.arrays.items():
            # We do *not* set COMPUTED_ON_DISK items to the C-struct here, because we have no
            # way of knowing (in this function) what is required to load in, and we don't want
            # to unnecessarily load things in. We leave it to the user to ensure that all
            # required arrays are loaded into memory before calling this function.
            if array.state.initialized:
                self._struct.expose_to_c(array, name)

        for k in self._struct.primitive_fields:
            if getattr(self, k) is not None:
                setattr(self._cstruct, k, getattr(self, k))

    def pull_from_backend(self):
        """Sync the current state of the object with the underlying C-struct.

        This will pull any primitives calculated in the backend to the python object.
        Arrays are passed in as pointers, and do not need to be copied back.
        """
        for k in self._struct.primitive_fields:
            setattr(self, k, getattr(self._cstruct, k))

    def get(self, ary: str | Array):
        """If possible, load an array from disk, storing it and returning the underlying array."""
        if isinstance(ary, str):
            name = ary
            try:
                ary = self.arrays[ary]
            except KeyError as e:
                try:
                    return getattr(self, ary)  # could be a different attribute...
                except AttributeError:
                    raise AttributeError(f"The array {ary} does not exist") from e
        elif names := [name for name, x in self.arrays.items() if x is ary]:
            name = names[0]
        else:
            raise ValueError("The given array is not a part of this instance.")

        if not ary.state.on_disk and not ary.state.initialized:
            raise ValueError(f"Array '{name}' is not on disk and not initialized.")

        if ary.state.on_disk and not ary.state.computed_in_mem:
            ary = ary.loaded_from_disk()
            setattr(self, name, ary)

        return ary._value

    def set(self, name: str, value: Any):
        """Set the value of an array."""
        if name not in self.arrays:
            try:
                setattr(self, name, value)
            except AttributeError:
                raise AttributeError(f"The attribute '{name}' does not exist") from None
        else:
            setattr(self, name, self.arrays[name].with_value(value))

    def prepare(
        self,
        flush: Sequence[str] | None = None,
        keep: Sequence[str] | None = None,
        force: bool = False,
    ):
        """Prepare the instance for being passed to another function.

        This will flush all arrays in "flush" from memory, and ensure all arrays
        in "keep" are in memory. At least one of these must be provided. By default,
        the complement of the given parameter is all flushed/kept.

        Parameters
        ----------
        flush
            Arrays to flush out of memory. Note that if no file is associated with this
            instance, these arrays will be lost forever.
        keep
            Arrays to keep or load into memory. Note that if these do not already
            exist, they will be loaded from file (if the file exists). Only one of
            ``flush`` and ``keep`` should be specified.
        force
            Whether to force flushing arrays even if no disk storage exists.
        """
        if flush is None and keep is None:
            raise ValueError("Must provide either flush or keep")

        if flush is not None and keep is None:
            keep = [k for k in self.arrays if k not in flush]
        elif flush is None:
            flush = [
                k
                for k, array in self.arrays.items()
                if k not in keep and array.state.initialized
            ]

        flush = flush or []
        keep = keep or []

        for k in flush:
            self._remove_array(k, force=force)

        # For everything we want to keep, we check if it is computed in memory,
        # and if not, load it from disk.
        for k in keep:
            self.get(k)

    def _remove_array(self, k: str, *, force=False):
        array = self.arrays[k]
        state = array.state

        if not state.initialized:
            warnings.warn(
                f"Trying to remove array that isn't yet created: {k}", stacklevel=2
            )
            return

        if state.computed_in_mem and not state.on_disk and not force:
            # if we don't have the array on disk, don't purge unless we really want to
            warnings.warn(
                f"Trying to purge array '{k}' from memory that hasn't been stored! Use force=True if you meant to do this.",
                stacklevel=2,
            )
            return

        if state.c_has_active_memory:
            lib.free(getattr(self._cstruct, k))

        setattr(self, k, array.without_value())

    def purge(self, force=False):
        """Flush all the boxes out of memory.

        Parameters
        ----------
        force
            Whether to force the purge even if no disk storage exists.
        """
        self.prepare(keep=[], force=force)

    def has(self, name: str) -> bool:
        """Whether the named array currently has data available, in memory or on disk.

        Reading the attribute of the same name is only meaningful when this is true;
        otherwise it raises, because there is no data anywhere to give you. Use this
        rather than testing the attribute against None: an array that exists but has
        never been computed is not the same thing as an optional array that this set
        of inputs doesn't produce (for which the attribute *is* None).
        """
        array = self.arrays.get(name)
        return array is not None and (
            array.state.computed_in_mem or array.state.on_disk
        )

    def load_all(self):
        """Load all possible arrays into memory."""
        for x in self.arrays:
            self.get(x)

    @property
    def is_computed(self) -> bool:
        """Whether this instance has been computed at all.

        This is true either if the current instance has called :meth:`compute`,
        or if it has a current existing :attr:`path` pointing to stored data,
        or if such a path exists.

        Just because the instance has been computed does *not* mean that all
        relevant quantities are available -- some may have been purged from
        memory without writing. Use :meth:`has` to check whether certain arrays
        are available.
        """
        return any(v.state.is_computed for v in self.arrays.values())

    def ensure_arrays_computed(self, *arrays, load=False) -> bool:
        """Check if the given arrays are computed (not just initialized)."""
        if not self.is_computed:
            return False

        computed = all(self.arrays[k].state.is_computed for k in arrays)

        if computed and load:
            self.prepare(keep=arrays, flush=[])

        return computed

    def ensure_arrays_inited(self, *arrays, init=False) -> bool:
        """Check if the given arrays are initialized (or computed)."""
        inited = all(self.arrays[k].state.initialized for k in arrays)

        if init and not inited:
            self._init_arrays()
        return True

    @abstractmethod
    def get_required_input_arrays(self, input_box: Self) -> list[str]:
        """Return all input arrays required to compute this object."""

    def ensure_input_computed(self, input_box: Self, load: bool = False) -> bool:
        """Ensure all the inputs have been computed."""
        if input_box.dummy:
            return True

        arrays = self.get_required_input_arrays(input_box)
        if input_box.initial:
            return input_box.ensure_arrays_inited(*arrays, init=load)

        return input_box.ensure_arrays_computed(*arrays, load=load)

    def summarize(self, indent: int = 0) -> str:
        """Generate a string summary of the struct."""
        indent = indent * "    "

        # print array type and column headings
        out = (
            f"\n{indent}{self.__class__.__name__:>25}    "
            + "   1st:         End:         Min:         Max:         Mean:         \n"
        )

        # print array extrema and means
        for fieldname, array in self.arrays.items():
            state = array.state
            if not state.initialized:
                out += f"{indent}    {fieldname:>25}:  uninitialized\n"
            elif not state.is_computed:
                out += f"{indent}    {fieldname:>25}:  initialized\n"
            elif not state.computed_in_mem:
                out += f"{indent}    {fieldname:>25}:  computed on disk\n"
            else:
                x = self.get(fieldname).flatten()
                if len(x) > 0:
                    out += f"{indent}    {fieldname:>25}: {x[0]:11.4e}, {x[-1]:11.4e}, {x.min():11.4e}, {x.max():11.4e}, {np.mean(x):11.4e}\n"
                else:
                    out += f"{indent}    {fieldname:>25}: size zero\n"

        # print primitive fields
        out += "".join(
            f"{indent}    {fieldname:>25}: {getattr(self, fieldname, 'non-existent')}\n"
            for fieldname in self._struct.primitive_fields
        )

        return out

    @classmethod
    def _log_call_arguments(cls, *args):
        logger.debug(f"Calling {cls._c_compute_function.__name__} with following args:")

        for arg in args:
            if isinstance(arg, OutputStruct):
                for line in arg.summarize(indent=1).split("\n"):
                    logger.debug(line)
            elif isinstance(arg, InputStruct):
                for line in str(arg).split("\n"):
                    logger.debug(f"    {line}")
            else:
                logger.debug(f"    {arg}")

    def _ensure_arguments_exist(self, *args):
        for arg in args:
            if (
                isinstance(arg, OutputStruct)
                and not arg.dummy
                and not self.ensure_input_computed(arg, load=True)
            ):
                raise ValueError(
                    f"Trying to use {arg.__class__.__name__} to compute "
                    f"{self.__class__.__name__}, but some required arrays "
                    f"are not computed!\nArrays required: "
                    f"{self.get_required_input_arrays(arg)}\n"
                    f"Current State: {[(k, str(v.state)) for k, v in self.arrays.items()]}"
                )

    def _compute(self, allow_already_computed: bool = False, *args):
        """Compute the actual function that fills this struct."""
        # Check that all required inputs are really computed, and load them into memory
        # if they're not already.
        self._ensure_arguments_exist(*args)

        # Write a detailed message about call arguments if debug turned on.
        if logger.getEffectiveLevel() <= logging.DEBUG:
            self._log_call_arguments(*args)

        # Construct the args. All StructWrapper objects need to actually pass their
        # underlying cstruct, rather than themselves.
        inputs = [
            arg._cstruct if isinstance(arg, OutputStruct | InputStruct) else arg
            for arg in args
        ]
        # Sync the python/C memory
        self.push_to_backend()
        for arg in args:
            if isinstance(arg, OutputStruct):
                arg.push_to_backend()

        # Ensure we haven't already tried to compute this instance.
        if self.is_computed and not allow_already_computed:
            raise ValueError(
                f"You are trying to compute {self.__class__.__name__}, but it has already been computed."
            )

        # Perform the C computation
        try:
            exitcode = self._c_compute_function(*inputs, self._cstruct)
        except TypeError:
            logger.error(f"Arguments to {self._c_compute_function.__name__}: {inputs}")
            raise

        _process_exitcode(exitcode, self._c_compute_function, args)

        for name, array in self.arrays.items():
            setattr(self, name, array.computed())

        self.pull_from_backend()
        return self

    @classmethod
    @abstractmethod
    def new(cls, inputs: InputParameters, **kwargs) -> Self:
        """Instantiate the class from InputParameters."""

    def get_full_size(self) -> int:
        """Return the size of the object in bytes.

        This represents the size of the object if it is fully initialized/computed
        and all in memory. Equivalently, it is close to the file size on disk.
        """
        size = 0
        for ary in self.arrays.values():
            size += np.prod(ary.shape) * np.dtype(ary.dtype).itemsize
        return size


@expose_arrays
@attrs.define(slots=False, kw_only=True)
class InitialConditions(OutputStruct):
    """A class representing an InitialConditions C-struct."""

    _c_compute_function = lib.ComputeInitialConditions
    _meta = False
    _compat_hash = _HashType.user_cosmo

    _lowres_density = _arrayfield()
    _lowres_vx = _arrayfield(optional=True)
    _lowres_vy = _arrayfield(optional=True)
    _lowres_vz = _arrayfield(optional=True)
    _hires_density = _arrayfield()
    _hires_vx = _arrayfield(optional=True)
    _hires_vy = _arrayfield(optional=True)
    _hires_vz = _arrayfield(optional=True)

    _lowres_vx_2LPT = _arrayfield(optional=True)
    _lowres_vy_2LPT = _arrayfield(optional=True)
    _lowres_vz_2LPT = _arrayfield(optional=True)
    _hires_vx_2LPT = _arrayfield(optional=True)
    _hires_vy_2LPT = _arrayfield(optional=True)
    _hires_vz_2LPT = _arrayfield(optional=True)

    _lowres_vcb = _arrayfield(optional=True)

    @classmethod
    def new(cls, inputs: InputParameters, **kw) -> Self:
        """Create a new instance, given a set of input parameters."""
        shape = (inputs.simulation_options.HII_DIM,) * 2 + (
            int(
                inputs.simulation_options.NON_CUBIC_FACTOR
                * inputs.simulation_options.HII_DIM
            ),
        )
        hires_shape = (inputs.simulation_options.DIM,) * 2 + (
            int(
                inputs.simulation_options.NON_CUBIC_FACTOR
                * inputs.simulation_options.DIM
            ),
        )

        out = {
            "lowres_density": Array(
                shape,
                dtype=np.float32,
                unit=un.dimensionless_unscaled,
                description="Low-resolution linear matter density contrast.",
            ),
            "hires_density": Array(
                hires_shape,
                dtype=np.float32,
                unit=un.dimensionless_unscaled,
                description="High-resolution linear matter density contrast.",
            ),
        }
        if inputs.matter_options.PERTURB_ON_HIGH_RES:
            out |= {
                "hires_vx": Array(
                    hires_shape,
                    dtype=np.float32,
                    unit=un.Mpc,
                    description="Growth-factor-independent comoving displacement along x, first order.",
                ),
                "hires_vy": Array(
                    hires_shape,
                    dtype=np.float32,
                    unit=un.Mpc,
                    description="Growth-factor-independent comoving displacement along y, first order.",
                ),
                "hires_vz": Array(
                    hires_shape,
                    dtype=np.float32,
                    unit=un.Mpc,
                    description="Growth-factor-independent comoving displacement along z, first order.",
                ),
            }
        else:
            out |= {
                "lowres_vx": Array(
                    shape,
                    dtype=np.float32,
                    unit=un.Mpc,
                    description="Growth-factor-independent comoving displacement along x, first order.",
                ),
                "lowres_vy": Array(
                    shape,
                    dtype=np.float32,
                    unit=un.Mpc,
                    description="Growth-factor-independent comoving displacement along y, first order.",
                ),
                "lowres_vz": Array(
                    shape,
                    dtype=np.float32,
                    unit=un.Mpc,
                    description="Growth-factor-independent comoving displacement along z, first order.",
                ),
            }

        if inputs.matter_options.PERTURB_ALGORITHM == "2LPT":
            out |= {
                "hires_vx_2LPT": Array(
                    hires_shape,
                    dtype=np.float32,
                    unit=un.Mpc,
                    description="Growth-factor-independent comoving displacement along x, second order.",
                ),
                "hires_vy_2LPT": Array(
                    hires_shape,
                    dtype=np.float32,
                    unit=un.Mpc,
                    description="Growth-factor-independent comoving displacement along y, second order.",
                ),
                "hires_vz_2LPT": Array(
                    hires_shape,
                    dtype=np.float32,
                    unit=un.Mpc,
                    description="Growth-factor-independent comoving displacement along z, second order.",
                ),
            }
            if not inputs.matter_options.PERTURB_ON_HIGH_RES:
                out |= {
                    "lowres_vx_2LPT": Array(
                        shape,
                        dtype=np.float32,
                        unit=un.Mpc,
                        description="Growth-factor-independent comoving displacement along x, second order.",
                    ),
                    "lowres_vy_2LPT": Array(
                        shape,
                        dtype=np.float32,
                        unit=un.Mpc,
                        description="Growth-factor-independent comoving displacement along y, second order.",
                    ),
                    "lowres_vz_2LPT": Array(
                        shape,
                        dtype=np.float32,
                        unit=un.Mpc,
                        description="Growth-factor-independent comoving displacement along z, second order.",
                    ),
                }

        if inputs.matter_options.V_CB_MODEL == "FLUCTS":
            out["lowres_vcb"] = Array(
                shape,
                dtype=np.float32,
                unit=_RELATIVE_VELOCITY_UNIT,
                description=(
                    "Amplitude of the relative velocity between baryon and cold dark "
                    "matter at kinematic decoupling"
                ),
            )

        return cls(inputs=inputs, **out, **kw)

    @classmethod
    def dummy(cls):
        """Create a dummy instance, for passing to C when the ICs are not needed."""
        return cls.new(inputs=InputParameters(random_seed=1), dummy=True)

    def prepare_for_perturb(self, force: bool = False):
        """Ensure the ICs have all the boxes loaded for perturb, but no extra."""
        keep = ["hires_density"]

        if not self.matter_options.PERTURB_ON_HIGH_RES:
            keep.append("lowres_density")
            keep.append("lowres_vx")
            keep.append("lowres_vy")
            keep.append("lowres_vz")

            if self.matter_options.PERTURB_ALGORITHM == "2LPT":
                keep.append("lowres_vx_2LPT")
                keep.append("lowres_vy_2LPT")
                keep.append("lowres_vz_2LPT")

        else:
            keep.append("hires_vx")
            keep.append("hires_vy")
            keep.append("hires_vz")

            if self.matter_options.PERTURB_ALGORITHM == "2LPT":
                keep.append("hires_vx_2LPT")
                keep.append("hires_vy_2LPT")
                keep.append("hires_vz_2LPT")

        if self.matter_options.V_CB_MODEL == "FLUCTS":
            keep.append("lowres_vcb")

        self.prepare(keep=keep, force=force)

    def prepare_for_spin_temp(self, force: bool = False):
        """Ensure ICs have all boxes required for spin_temp, and no more."""
        keep = []
        if self.matter_options.V_CB_MODEL == "FLUCTS":
            keep.append("lowres_vcb")

        if self.matter_options.lagrangian_source_grid:
            if not self.matter_options.PERTURB_ON_HIGH_RES:
                keep.append("lowres_density")
                keep.append("lowres_vx")
                keep.append("lowres_vy")
                keep.append("lowres_vz")

                if self.matter_options.PERTURB_ALGORITHM == "2LPT":
                    keep.append("lowres_vx_2LPT")
                    keep.append("lowres_vy_2LPT")
                    keep.append("lowres_vz_2LPT")

            else:
                keep.append("hires_density")
                keep.append("hires_vx")
                keep.append("hires_vy")
                keep.append("hires_vz")

                if self.matter_options.PERTURB_ALGORITHM == "2LPT":
                    keep.append("hires_vx_2LPT")
                    keep.append("hires_vy_2LPT")
                    keep.append("hires_vz_2LPT")

        self.prepare(keep=keep, force=force)

    def get_required_input_arrays(self, input_box: OutputStruct) -> list[str]:
        """Return all input arrays required to compute this object."""
        return []

    def compute(self, allow_already_computed: bool = False):
        """Compute the function."""
        return self._compute(
            allow_already_computed,
            self.random_seed,
        )


@expose_arrays
@attrs.define(slots=False, kw_only=True)
class OutputStructZ(OutputStruct):
    """The same as an OutputStruct, but containing a redshift."""

    _meta = True
    redshift: float = attrs.field(converter=float)

    @classmethod
    def dummy(cls):
        """Create a dummy instance with the given inputs."""
        return cls.new(inputs=InputParameters(random_seed=1), redshift=-1.0, dummy=True)

    @classmethod
    def initial(cls, inputs):
        """Create a dummy instance with the given inputs."""
        return cls.new(inputs=inputs, redshift=-1.0, initial=True)


@expose_arrays
@attrs.define(slots=False, kw_only=True)
class PerturbedField(OutputStructZ):
    """A class containing all perturbed field boxes."""

    _c_compute_function = lib.ComputePerturbedField
    _meta = False
    _compat_hash = _HashType.zgrid

    _density = _arrayfield()
    _velocity_z = _arrayfield(optional=True)
    _velocity_x = _arrayfield(optional=True)
    _velocity_y = _arrayfield(optional=True)

    @classmethod
    def new(cls, inputs: InputParameters, redshift: float, **kw) -> Self:
        """Create a new PerturbedField instance with the given inputs.

        Parameters
        ----------
        inputs : InputParameters
            The input parameters defining the output struct.
        redshift : float
            The redshift at which to compute fields.

        Other Parameters
        ----------------
        All other parameters are passed through to the :class:`PerturbedField`
        constructor.
        """
        dim = inputs.simulation_options.HII_DIM

        shape = (dim, dim, int(inputs.simulation_options.NON_CUBIC_FACTOR * dim))

        out = {
            "density": Array(
                shape,
                dtype=np.float32,
                unit=un.dimensionless_unscaled,
                description="Evolved matter density contrast.",
            ),
        }

        # No need for velocities in a homogeneous universe!
        if dim > 1:
            out["velocity_z"] = Array(
                shape,
                dtype=np.float32,
                unit=_VELOCITY_UNIT,
                description="Comoving peculiar velocity along z.",
            )
            if inputs.matter_options.KEEP_3D_VELOCITIES:
                out["velocity_x"] = Array(
                    shape,
                    dtype=np.float32,
                    unit=_VELOCITY_UNIT,
                    description="Comoving peculiar velocity along x.",
                )
                out["velocity_y"] = Array(
                    shape,
                    dtype=np.float32,
                    unit=_VELOCITY_UNIT,
                    description="Comoving peculiar velocity along y.",
                )

        return cls(inputs=inputs, redshift=redshift, **out, **kw)

    def get_required_input_arrays(self, input_box: OutputStruct) -> list[str]:
        """Return all input arrays required to compute this object."""
        required = []

        if not isinstance(input_box, InitialConditions):
            # Kept as ValueError (not TypeError): part of the public API contract,
            # asserted verbatim by
            # tests/test_output_structs.py::test_bad_required_array.
            raise ValueError(  # noqa: TRY004
                f"{type(input_box)} is not an input required for PerturbedField!"
            )

        # Always require hires_density
        required += ["hires_density"]

        if self.matter_options.PERTURB_ON_HIGH_RES:
            required += ["hires_vx", "hires_vy", "hires_vz"]

            if self.matter_options.PERTURB_ALGORITHM == "2LPT":
                required += ["hires_vx_2LPT", "hires_vy_2LPT", "hires_vz_2LPT"]

        else:
            required += ["lowres_density", "lowres_vx", "lowres_vy", "lowres_vz"]

            if self.matter_options.PERTURB_ALGORITHM == "2LPT":
                required += [
                    "lowres_vx_2LPT",
                    "lowres_vy_2LPT",
                    "lowres_vz_2LPT",
                ]

        if self.matter_options.V_CB_MODEL == "FLUCTS":
            required.append("lowres_vcb")

        return required

    def compute(self, *, allow_already_computed: bool = False, ics: InitialConditions):
        """Compute the function."""
        return self._compute(
            allow_already_computed,
            self.redshift,
            ics,
        )

    @property
    def velocity(self):
        """The velocity of the box in the 3rd dimension (for backwards compat)."""
        return self.velocity_z  # for backwards compatibility


@attrs.define(frozen=True, slots=True)
class Halo:
    """Represents a single halo from a HaloCatalog.

    This class wraps individual halo data extracted from a HaloCatalog,
    providing easy access to its properties (mass, coordinates, RNG seeds, etc.).
    """

    mass: float
    coords: np.ndarray
    redshift: float
    star_rng: float | None = None
    sfr_rng: float | None = None
    xray_rng: float | None = None


@expose_arrays
@attrs.define(slots=False, kw_only=True)
class HaloCatalog(OutputStructZ):
    """A class containing all fields related to halos."""

    _c_compute_function = lib.ComputeHaloCatalog
    _meta = False
    desc_redshift: float | None = attrs.field(default=None)
    _compat_hash = _HashType.zgrid

    _halo_masses = _arrayfield()
    _star_rng = _arrayfield()
    _sfr_rng = _arrayfield()
    _xray_rng = _arrayfield()
    _halo_coords = _arrayfield()
    n_halos: int = attrs.field(default=None)
    buffer_size: int = attrs.field(default=None)

    @classmethod
    def new(
        cls,
        inputs: InputParameters,
        redshift: float,
        buffer_size: float | None = None,
        **kw,
    ) -> Self:
        """Create a new PerturbedHaloCatalog instance with the given inputs.

        Parameters
        ----------
        inputs : InputParameters
            The input parameters defining the output struct.
        redshift : float
            The redshift at which to compute fields.

        Other Parameters
        ----------------
        All other parameters are passed through to the :class:`PerturbedHaloCatalog`
        constructor.
        """
        from .cfuncs import get_halo_catalog_buffer_size

        if kw.get("dummy", False):
            buffer_size = 0
        elif buffer_size is None:
            buffer_size = get_halo_catalog_buffer_size(
                redshift=redshift,
                inputs=inputs,
            )

        return cls(
            inputs=inputs,
            halo_masses=Array(
                (buffer_size,),
                dtype=np.float32,
                unit=un.M_sun,
                description="An array containing the halo masses in the catalog",
            ),
            star_rng=Array(
                (buffer_size,),
                dtype=np.float32,
                unit=un.dimensionless_unscaled,
                description="Correlated Gaussian random variate for the stellar mass scaling relation.",
            ),
            sfr_rng=Array(
                (buffer_size,),
                dtype=np.float32,
                unit=un.dimensionless_unscaled,
                description="Correlated Gaussian random variate for the star-formation rate scaling relation.",
            ),
            xray_rng=Array(
                (buffer_size,),
                dtype=np.float32,
                unit=un.dimensionless_unscaled,
                description="Correlated Gaussian random variate for the X-ray luminosity scaling relation.",
            ),
            halo_coords=Array(
                (buffer_size, 3),
                dtype=np.float32,
                unit=un.Mpc,
                description=(
                    "An (N,3) matrix containing the comoving coordinates of the halos "
                    "in the catalog. Different rows correspond to different halos, "
                    "while different columns correspond to different coordinates in space."
                ),
            ),
            redshift=redshift,
            buffer_size=buffer_size,
            **kw,
        )

    def trim_to_n_halos(self) -> Self:
        """Trim the halo catalog to have its size the same as the actual number of halos."""
        self.buffer_size = self.n_halos
        for name, array in self.arrays.items():
            new_shape = (self.n_halos, *array.shape[1:])
            new_array = array.trimmed(new_shape)
            setattr(self, name, new_array)

    def get_required_input_arrays(self, input_box: OutputStruct) -> list[str]:
        """Return all input arrays required to compute this object."""
        required = []
        if isinstance(input_box, InitialConditions):
            if self.matter_options.SOURCE_MODEL == "CHMF-SAMPLER":
                # when the sampler is on, the grids are only needed for the first sample
                if self.desc_redshift <= 0:
                    required += ["hires_density"]
                    required += ["lowres_density"]
            # without the sampler, dexm needs the hires density at each redshift
            else:
                required += ["hires_density"]
        elif isinstance(input_box, HaloCatalog):
            if self.matter_options.SOURCE_MODEL == "CHMF-SAMPLER":
                required += [
                    "halo_masses",
                    "halo_coords",
                    "star_rng",
                    "sfr_rng",
                    "xray_rng",
                ]
        else:
            # Kept as ValueError (not TypeError): part of the public API contract,
            # asserted verbatim by
            # tests/test_output_structs.py::test_bad_required_array.
            raise ValueError(  # noqa: TRY004
                f"{type(input_box)} is not an input required for HaloCatalog!"
            )
        return required

    def compute(
        self,
        *,
        descendant_halos: HaloCatalog,
        ics: InitialConditions,
        allow_already_computed: bool = False,
    ):
        """Compute the function."""
        return self._compute(
            allow_already_computed,
            self.desc_redshift,
            self.redshift,
            ics,
            ics.random_seed,
            descendant_halos,
        )

    def __getitem__(self, index: int) -> Halo:
        """Get a specific halo by index."""
        if not isinstance(index, int) or index < 0 or index >= self.n_halos:
            raise IndexError(f"Halo index {index} out of range [0, {self.n_halos})")
        return Halo(
            mass=float(self.halo_masses[index]),
            coords=self.halo_coords[index].copy(),
            redshift=self.redshift,
            star_rng=float(self.star_rng[index]),
            sfr_rng=float(self.sfr_rng[index]),
            xray_rng=float(self.xray_rng[index]),
        )

    def __iter__(self):
        """Iterate over halos in the catalog, yielding Halo objects."""
        for i in range(self.n_halos):
            yield self[i]

    def __len__(self):
        """Return the number of halos in the catalog."""
        return self.n_halos


@expose_arrays
@attrs.define(slots=False, kw_only=True)
class PerturbedHaloCatalog(OutputStructZ):
    """A class to hold a HaloCatalog whose coordinates are in real (Eulerian) space."""

    _c_compute_function = lib.ComputePerturbedHaloCatalog
    _meta = False
    desc_redshift: float | None = attrs.field(default=None)
    _compat_hash = _HashType.zgrid

    _halo_masses = _arrayfield()
    _halo_coords = _arrayfield()

    _sfr_acg = _arrayfield()
    _stellar_masses_acg = _arrayfield()
    _n_ion = _arrayfield()
    _xray_luminosity = _arrayfield(optional=True)
    _fesc_weighted_sfr = _arrayfield(optional=True)

    _stellar_masses_mcg = _arrayfield(optional=True)
    _sfr_mcg = _arrayfield(optional=True)

    n_halos: int = attrs.field(default=None)
    buffer_size: int = attrs.field(default=None)

    @classmethod
    def new(
        cls,
        inputs: InputParameters,
        redshift: float,
        buffer_size: float | None = None,
        **kw,
    ) -> Self:
        """Create a new PerturbedHaloCatalog instance with the given inputs.

        Parameters
        ----------
        inputs : InputParameters
            The input parameters defining the output struct.
        redshift : float
            The redshift at which to compute fields.

        Other Parameters
        ----------------
        All other parameters are passed through to the :class:`PerturbedHaloCatalog`
        constructor.
        """
        from .cfuncs import get_halo_catalog_buffer_size

        if kw.get("dummy", False):
            buffer_size = 0
        elif buffer_size is None:
            buffer_size = get_halo_catalog_buffer_size(
                redshift=redshift,
                inputs=inputs,
            )

        out = {
            "halo_coords": Array(
                (buffer_size, 3),
                dtype=np.float32,
                unit=un.Mpc,
                description=(
                    "An (N,3) matrix containing the comoving coordinates of the perturbed halos "
                    "in the catalog. Different rows correspond to different halos, "
                    "while different columns correspond to different coordinates in space."
                ),
            ),
            "halo_masses": Array(
                (buffer_size,),
                dtype=np.float32,
                unit=un.M_sun,
                description="An array containing the halo masses in the catalog",
            ),
            "stellar_masses_acg": Array(
                (buffer_size,),
                dtype=np.float32,
                unit=un.M_sun,
                description="Stellar mass in atomic-cooling galaxies.",
            ),
            "sfr_acg": Array(
                (buffer_size,),
                dtype=np.float32,
                unit=_SFR_UNIT,
                description="Star-formation rate in atomic-cooling galaxies.",
            ),
            "n_ion": Array(
                (buffer_size,),
                dtype=np.float32,
                unit=un.Mpc**3,
                description="Volume-equivalent escaped ionizing-photon contribution.",
            ),
        }
        if inputs.astro_options.USE_TS_FLUCT:
            out["xray_luminosity"] = Array(
                (buffer_size,),
                dtype=np.float32,
                unit=_XRAY_LUMINOSITY_UNIT,
                description="X-ray luminosity.",
            )
        if inputs.astro_options.RECOMB_MODEL != "none":
            out["fesc_weighted_sfr"] = Array(
                (buffer_size,),
                dtype=np.float32,
                unit=_SFR_UNIT,
                description="Star-formation rate weighted by ionizing yield and escape fraction.",
            )
        if inputs.astro_options.USE_MCGS:
            out["stellar_masses_mcg"] = Array(
                (buffer_size,),
                dtype=np.float32,
                unit=un.M_sun,
                description="Stellar mass in molecular-cooling galaxies.",
            )
            out["sfr_mcg"] = Array(
                (buffer_size,),
                dtype=np.float32,
                unit=_SFR_UNIT,
                description="Star-formation rate in molecular-cooling galaxies.",
            )

        return cls(
            inputs=inputs,
            redshift=redshift,
            buffer_size=buffer_size,
            **out,
            **kw,
        )

    def get_required_input_arrays(self, input_box: OutputStruct) -> list[str]:
        """Return all input arrays required to compute this object."""
        required = []
        if isinstance(input_box, InitialConditions):
            if self.matter_options.PERTURB_ON_HIGH_RES:
                required += ["hires_vx", "hires_vy", "hires_vz"]
            else:
                required += ["lowres_vx", "lowres_vy", "lowres_vz"]

            if self.matter_options.PERTURB_ALGORITHM == "2LPT":
                required += [f"{k}_2LPT" for k in required]

            if self.matter_options.V_CB_MODEL == "FLUCTS":
                required += ["lowres_vcb"]

        elif isinstance(input_box, TsBox):
            if self.astro_options.USE_MCGS:
                required += ["J_21_LW"]
        elif isinstance(input_box, IonizedBox):
            required += ["ionisation_rate_G12", "z_reion"]

        elif isinstance(input_box, HaloCatalog):
            required += [
                "halo_coords",
                "halo_masses",
                "star_rng",
                "sfr_rng",
                "xray_rng",
            ]
        else:
            # Kept as ValueError (not TypeError): part of the public API contract,
            # asserted verbatim by
            # tests/test_output_structs.py::test_bad_required_array.
            raise ValueError(  # noqa: TRY004
                f"{type(input_box)} is not an input required for PerturbedHaloCatalog!"
            )

        return required

    def compute(
        self,
        *,
        ics: InitialConditions,
        previous_spin_temp: TsBox,
        previous_ionize_box: IonizedBox,
        halo_catalog: HaloCatalog,
        allow_already_computed: bool = False,
    ):
        """Compute the function."""
        return self._compute(
            allow_already_computed,
            self.redshift,
            ics,
            previous_spin_temp,
            previous_ionize_box,
            halo_catalog,
        )

    def __getitem__(self, index: int) -> Halo:
        """Get a specific halo by index."""
        if not isinstance(index, int) or index < 0 or index >= self.n_halos:
            raise IndexError(f"Halo index {index} out of range [0, {self.n_halos})")
        return Halo(
            mass=float(self.halo_masses[index]),
            coords=self.halo_coords[index].copy(),
            redshift=self.redshift,
        )

    def __iter__(self):
        """Iterate over halos in the catalog, yielding Halo objects."""
        for i in range(self.n_halos):
            yield self[i]

    def __len__(self):
        """Return the number of halos in the catalog."""
        return self.n_halos


@expose_arrays
@attrs.define(slots=False, kw_only=True)
class EmissivityFields(OutputStructZ):
    """A class containing all gridded halo properties."""

    _meta = False
    _c_compute_function = lib.ComputeEmissivityFields

    _halo_number = _arrayfield(optional=True)
    _halo_mass_density = _arrayfield(optional=True)
    _stellar_mass_density_acg = _arrayfield(optional=True)
    _stellar_mass_density_mcg = _arrayfield(optional=True)
    _sfrd_acg = _arrayfield(optional=True)
    _sfrd_mcg = _arrayfield(optional=True)
    _xray_emissivity = _arrayfield(optional=True)
    _n_ion = _arrayfield()
    _fesc_weighted_sfrd = _arrayfield(optional=True)

    log10_mturn_acg_ave: float = attrs.field(default=None)
    log10_mturn_mcg_ave: float = attrs.field(default=None)

    @classmethod
    def new(cls, inputs: InputParameters, redshift: float, **kw) -> Self:
        """Create a new EmissivityFields instance with the given inputs.

        Parameters
        ----------
        inputs : InputParameters
            The input parameters defining the output struct.
        redshift : float
            The redshift at which to compute fields.

        Other Parameters
        ----------------
        All other parameters are passed through to the :class:`EmissivityFields`
        constructor.
        """
        dim = inputs.simulation_options.HII_DIM
        shape = (dim, dim, int(inputs.simulation_options.NON_CUBIC_FACTOR * dim))

        # TODO: right now it's a waste of memory and time to compute n_ion for Eulerian source models,
        # this might change in the future
        out = {
            "n_ion": Array(
                shape,
                dtype=np.float32,
                unit=un.dimensionless_unscaled,
                description="number of ionizing photons per baryon that escaped to the IGM.",
            )
        }

        # TODO: similarly, as above, fesc_weighted_sfrd is only needed for Lagrangian source models at the moment, but this might change
        if (
            inputs.astro_options.RECOMB_MODEL != "none"
            and inputs.matter_options.lagrangian_source_grid
        ):
            out["fesc_weighted_sfrd"] = Array(
                shape,
                dtype=np.float32,
                unit=_SFR_DENSITY_UNIT,
                description="Comoving star-formation-rate density weighted by ionizing yield and escape fraction.",
            )

        if inputs.astro_options.USE_TS_FLUCT:
            out["xray_emissivity"] = Array(
                shape,
                dtype=np.float32,
                unit=_XRAY_EMISSIVITY_UNIT,
                description="Comoving X-ray emissivity",
            )
            out["sfrd_acg"] = Array(
                shape,
                dtype=np.float32,
                unit=_SFR_DENSITY_UNIT,
                description="Comoving star-formation-rate density in atomic-cooling galaxies.",
            )
            if inputs.astro_options.USE_MCGS:
                out["sfrd_mcg"] = Array(
                    shape,
                    dtype=np.float32,
                    unit=_SFR_DENSITY_UNIT,
                    description="Comoving star-formation-rate density in molecular-cooling galaxies.",
                )

        if config["EXTRA_EMISSIVITY_FIELDS"]:
            out["halo_number"] = Array(
                shape,
                dtype=np.float32,
                unit=un.dimensionless_unscaled,
                description="number of halos per cell",
            )
            out["halo_mass_density"] = Array(
                shape,
                dtype=np.float32,
                unit=_MASS_DENSITY_UNIT,
                description="Comoving halo mass density.",
            )
            out["stellar_mass_density_acg"] = Array(
                shape,
                dtype=np.float32,
                unit=_MASS_DENSITY_UNIT,
                description="Comoving stellar mass density in atomic-cooling galaxies.",
            )
            if inputs.astro_options.USE_MCGS:
                out["stellar_mass_density_mcg"] = Array(
                    shape,
                    dtype=np.float32,
                    unit=_MASS_DENSITY_UNIT,
                    description="Comoving stellar mass density in molecular-cooling galaxies.",
                )

        return cls(
            inputs=inputs,
            redshift=redshift,
            **out,
            **kw,
        )

    def get_required_input_arrays(self, input_box: OutputStruct) -> list[str]:
        """Return all input arrays required to compute this object."""
        required = []
        if isinstance(input_box, HaloCatalog):
            if self.matter_options.has_discrete_halos:
                required += [
                    "halo_coords",
                    "halo_masses",
                    "star_rng",
                    "sfr_rng",
                    "xray_rng",
                ]
        elif isinstance(input_box, TsBox):
            if self.astro_options.USE_MCGS:
                required += ["J_21_LW"]
        elif isinstance(input_box, IonizedBox):
            required += ["ionisation_rate_G12", "z_reion"]
        elif isinstance(input_box, PerturbedField):
            if not self.matter_options.lagrangian_source_grid:
                required += ["density"]
        elif isinstance(input_box, InitialConditions):
            if self.matter_options.lagrangian_source_grid:
                if self.matter_options.PERTURB_ON_HIGH_RES:
                    required += ["hires_density", "hires_vx", "hires_vy", "hires_vz"]
                else:
                    required += [
                        "lowres_density",
                        "lowres_vx",
                        "lowres_vy",
                        "lowres_vz",
                    ]

                if self.matter_options.PERTURB_ALGORITHM == "2LPT":
                    required += [f"{k}_2LPT" for k in required if "_v" in k]

            if (
                self.matter_options.V_CB_MODEL == "FLUCTS"
                and self.astro_options.USE_MCGS
            ):
                required += ["lowres_vcb"]
        else:
            raise TypeError(
                f"{type(input_box)} is not an input required for EmissivityFields!"
            )

        return required

    def compute(
        self,
        *,
        initial_conditions: InitialConditions,
        perturbed_field: PerturbedField,
        halo_catalog: HaloCatalog,
        previous_spin_temp: TsBox,
        previous_ionize_box: IonizedBox,
        allow_already_computed: bool = False,
    ):
        """Compute the function."""
        return self._compute(
            allow_already_computed,
            self.redshift,
            initial_conditions,
            perturbed_field,
            halo_catalog,
            previous_spin_temp,
            previous_ionize_box,
        )

    def prepare_for_next_snapshot(self, next_z, force: bool = False):
        """Prepare the EmissivityFields for the next snapshot."""
        keep = []
        # We need to keep fields for interpolation only if we calculate the spin temperature
        if self.astro_options.USE_TS_FLUCT:
            # find maximum z
            d_max_needed = (
                self.cosmo_params.cosmo.comoving_distance(next_z)
                + self.astro_params.R_MAX_TS * un.Mpc
            )
            max_z_needed = z_at_value(
                self.cosmo_params.cosmo.comoving_distance, d_max_needed
            )

            z_arr = np.array(self.inputs.node_redshifts)
            # we need one redshift above the max z for interpolation, so find that value
            last_z_above = (
                z_arr[z_arr > max_z_needed].min()
                if z_arr.max() > max_z_needed
                else z_arr.max() + 1
            )

            # If we need the box, only keep the interpolated fields
            if self.redshift <= last_z_above:
                keep += ["sfrd_acg", "xray_emissivity"]
                if self.astro_options.USE_MCGS:
                    keep += ["sfrd_mcg"]
        # Only flush: the arrays we keep stay where they are. Those that are only on
        # disk (e.g. read from the cache) are read when a computation needs them.
        flush = [
            k
            for k, array in self.arrays.items()
            if k not in keep and array.state.initialized
        ]
        self.prepare(flush=flush, keep=[], force=force)

    @property
    def count(self) -> Array:
        """The halo number (per cell).

        This property is deprecated and will be removed in a future version.
        Please use `halo_number` directly instead.
        """
        warnings.warn(
            deprecation.DeprecatedWarning(
                "count",
                deprecated_in="4.3.0",
                removed_in="5.0.0",
                details="count is deprecated and will be removed in a future version. "
                "Please use halo_number directly instead.",
            ),
            stacklevel=2,
        )
        return self.halo_number

    @property
    def halo_mass(self) -> Array:
        """The halo mass density field.

        This property is deprecated and will be removed in a future version.
        Please use `halo_mass_density` directly instead.
        """
        warnings.warn(
            deprecation.DeprecatedWarning(
                "halo_mass",
                deprecated_in="4.3.0",
                removed_in="5.0.0",
                details="halo_mass is deprecated and will be removed in a future version. "
                "Please use halo_mass_density directly instead.",
            ),
            stacklevel=2,
        )
        return self.halo_mass_density

    @property
    def halo_stars(self) -> Array:
        """The stellar mass density field in ACGs.

        This property is deprecated and will be removed in a future version.
        Please use `stellar_mass_density_acg` directly instead.
        """
        warnings.warn(
            deprecation.DeprecatedWarning(
                "halo_stars",
                deprecated_in="4.3.0",
                removed_in="5.0.0",
                details="halo_stars is deprecated and will be removed in a future version. "
                "Please use stellar_mass_density_acg directly instead.",
            ),
            stacklevel=2,
        )
        return self.stellar_mass_density_acg

    @property
    def halo_stars_mini(self) -> Array:
        """The stellar mass density field in MCGs.

        This property is deprecated and will be removed in a future version.
        Please use `stellar_mass_density_mcg` directly instead.
        """
        warnings.warn(
            deprecation.DeprecatedWarning(
                "halo_stars_mini",
                deprecated_in="4.3.0",
                removed_in="5.0.0",
                details="halo_stars_mini is deprecated and will be removed in a future version. "
                "Please use stellar_mass_density_mcg directly instead.",
            ),
            stacklevel=2,
        )
        return self.stellar_mass_density_mcg

    @property
    def halo_sfr(self) -> Array:
        """The star formation rate density field in ACGs.

        This property is deprecated and will be removed in a future version.
        Please use `sfrd_acg` directly instead.
        """
        warnings.warn(
            deprecation.DeprecatedWarning(
                "halo_sfr",
                deprecated_in="4.3.0",
                removed_in="5.0.0",
                details="halo_sfr is deprecated and will be removed in a future version. "
                "Please use sfrd_acg directly instead.",
            ),
            stacklevel=2,
        )
        return self.sfrd_acg

    @property
    def halo_sfr_mini(self) -> Array:
        """The star formation rate density field in MCGs.

        This property is deprecated and will be removed in a future version.
        Please use `sfrd_mcg` directly instead.
        """
        warnings.warn(
            deprecation.DeprecatedWarning(
                "halo_sfr_mini",
                deprecated_in="4.3.0",
                removed_in="5.0.0",
                details="halo_sfr_mini is deprecated and will be removed in a future version. "
                "Please use sfrd_mcg directly instead.",
            ),
            stacklevel=2,
        )
        return self.sfrd_mcg

    @property
    def halo_xray(self) -> Array:
        """The X-ray emissivity field.

        This property is deprecated and will be removed in a future version.
        Please use `xray_emissivity` directly instead.
        """
        warnings.warn(
            deprecation.DeprecatedWarning(
                "halo_xray",
                deprecated_in="4.3.0",
                removed_in="5.0.0",
                details="halo_xray is deprecated and will be removed in a future version. "
                "Please use xray_emissivity directly instead.",
            ),
            stacklevel=2,
        )
        return self.xray_emissivity

    @property
    def whalo_sfr(self) -> Array:
        """The star formation rate density field, weighted by escape fraction, in both ACGs and MCGs.

        This property is deprecated and will be removed in a future version.
        Please use `fesc_weighted_sfrd` directly instead.
        """
        warnings.warn(
            deprecation.DeprecatedWarning(
                "whalo_sfr",
                deprecated_in="4.3.0",
                removed_in="5.0.0",
                details="whalo_sfr is deprecated and will be removed in a future version. "
                "Please use fesc_weighted_sfrd directly instead.",
            ),
            stacklevel=2,
        )
        return self.fesc_weighted_sfrd

    @property
    def log10_Mcrit_ACG_ave(self) -> float:
        """The average log10 of the turnover mass for ACGs.

        This property is deprecated and will be removed in a future version.
        Please use `log10_mturn_acg_ave` directly instead.
        """
        warnings.warn(
            deprecation.DeprecatedWarning(
                "log10_Mcrit_ACG_ave",
                deprecated_in="4.3.0",
                removed_in="5.0.0",
                details="log10_Mcrit_ACG_ave is deprecated and will be removed in a future version. "
                "Please use log10_mturn_acg_ave directly instead.",
            ),
            stacklevel=2,
        )
        return self.log10_mturn_acg_ave

    @property
    def log10_Mcrit_MCG_ave(self) -> float:
        """The average log10 of the turnover mass for MCGs.

        This property is deprecated and will be removed in a future version.
        Please use `log10_mturn_mcg_ave` directly instead.
        """
        warnings.warn(
            deprecation.DeprecatedWarning(
                "log10_Mcrit_MCG_ave",
                deprecated_in="4.3.0",
                removed_in="5.0.0",
                details="log10_Mcrit_MCG_ave is deprecated and will be removed in a future version. "
                "Please use log10_mturn_mcg_ave directly instead.",
            ),
            stacklevel=2,
        )
        return self.log10_mturn_mcg_ave


@expose_arrays
@attrs.define(slots=False, kw_only=True)
class HaloBox(EmissivityFields):
    """Deprecated alias for :class:`EmissivityFields`.

    .. deprecated:: 4.3.0
        ``HaloBox`` was renamed to :class:`EmissivityFields`. This alias will be
        removed in v5.0.0.
    """

    _meta = True  # don't register as a separate output-struct kind

    def __attrs_post_init__(self):
        """Post-init.

        Warns about deprecation of HaloBox.
        """
        warnings.warn(
            deprecation.DeprecatedWarning(
                "HaloBox",
                deprecated_in="4.3.0",
                removed_in="5.0.0",
                details=(
                    "HaloBox has been renamed to EmissivityFields. "
                    "Please use EmissivityFields instead."
                ),
            ),
            stacklevel=2,
        )


@expose_arrays
@attrs.define(slots=False, kw_only=True)
class RadiationFieldsSetup(OutputStructZ):
    """A class containing the fields that are neccesary for setting up the radiation fields."""

    _meta = False
    _c_compute_function = lib.SetupRadiationFields

    # R-dependent arrays which are set once
    _zpp_avg = _arrayfield()
    _R_values = _arrayfield()
    _zpp_edges = _arrayfield()
    # Arrays for the filtered emissivity fields
    _filtered_sfrd_acg_for_lya = _arrayfield()
    _filtered_sfrd_mcg_for_lya = _arrayfield(optional=True)
    _filtered_xray_emissivity = _arrayfield()
    _filtered_sfrd_acg_for_lw = _arrayfield(optional=True)
    _filtered_sfrd_mcg_for_lw = _arrayfield(optional=True)
    # Frequency integral tables
    _freq_int_heat_tbl = _arrayfield()
    _freq_int_ion_tbl = _arrayfield()
    _freq_int_lya_tbl = _arrayfield()
    _freq_int_heat_tbl_diff = _arrayfield()
    _freq_int_ion_tbl_diff = _arrayfield()
    _freq_int_lya_tbl_diff = _arrayfield()
    # helpers for the interpolation
    _inverse_diff = _arrayfield()
    _m_xHII_low_box = _arrayfield()
    _inverse_val_box = _arrayfield()
    # arrays for R-dependent prefactors
    _lya_flux_continuum_prefactor_acg = _arrayfield(optional=True)
    _lya_flux_injected_prefactor_acg = _arrayfield(optional=True)
    _lya_flux_continuum_injected_prefactor_acg = _arrayfield(optional=True)
    _lyw_flux_prefactor_acg = _arrayfield(optional=True)
    _lyw_flux_prefactor_mcg = _arrayfield(optional=True)
    _lya_flux_continuum_prefactor_mcg = _arrayfield(optional=True)
    _lya_flux_injected_prefactor_mcg = _arrayfield(optional=True)
    _lya_flux_continuum_injected_prefactor_mcg = _arrayfield(optional=True)
    # array and floats required for the X-ray optical depth calculation
    _ave_log10_MturnLW = _arrayfield(optional=True)
    Q_HI_zp: float = attrs.field(default=1.0)
    x_e_ave_zp: float = attrs.field(default=0.0)
    # boolean to indicate whether there's enough light
    NO_LIGHT: bool = attrs.field(default=True)
    # maximum source redshift for the radiation fields calculation
    source_z_max: float = attrs.field(default=0.0)
    # redshifts of the input emissivity_fields
    emissivity_fields_redshifts: list[float] = attrs.field(factory=list)

    @classmethod
    def new(cls, inputs: InputParameters, redshift: float, **kw) -> Self:
        """Create a new RadiationFieldsSetup instance with the given inputs.

        Parameters
        ----------
        inputs : InputParameters
            The input parameters defining the output struct.
        redshift : float
            The redshift at which to compute fields.

        Other Parameters
        ----------------
        All other parameters are passed through to the :class:`RadiationFieldsSetup`
        constructor.
        """
        x_int_NXHII = 14  # defined in elec_interp.h
        shape = (inputs.simulation_options.HII_DIM,) * 2 + (
            int(
                inputs.simulation_options.NON_CUBIC_FACTOR
                * inputs.simulation_options.HII_DIM
            ),
        )

        out = {
            "R_values": Array(
                (inputs.astro_params.N_STEP_TS,),
                dtype=np.float64,
                unit=un.Mpc,
                description="Comoving radiation-shell radius.",
            ),
            "zpp_avg": Array(
                (inputs.astro_params.N_STEP_TS,),
                dtype=np.float64,
                unit=un.dimensionless_unscaled,
                description="Radiation-shell mean redshift.",
            ),
            "zpp_edges": Array(
                (inputs.astro_params.N_STEP_TS,),
                dtype=np.float64,
                unit=un.dimensionless_unscaled,
                description="Radiation-shell outer-edge redshift.",
            ),
            "freq_int_heat_tbl": Array(
                (x_int_NXHII, inputs.astro_params.N_STEP_TS),
                dtype=np.float64,
                unit=_HEATING_FREQ_INTEGRAL_UNIT,
                description="X-ray heating frequency integral.",
            ),
            "freq_int_ion_tbl": Array(
                (x_int_NXHII, inputs.astro_params.N_STEP_TS),
                dtype=np.float64,
                unit=_IONIZATION_FREQ_INTEGRAL_UNIT,
                description="X-ray ionization frequency integral.",
            ),
            "freq_int_lya_tbl": Array(
                (x_int_NXHII, inputs.astro_params.N_STEP_TS),
                dtype=np.float64,
                unit=_LYA_FREQ_INTEGRAL_UNIT,
                description="X-ray-induced Lyman-alpha frequency integral.",
            ),
            "freq_int_heat_tbl_diff": Array(
                (x_int_NXHII, inputs.astro_params.N_STEP_TS),
                dtype=np.float64,
                unit=_HEATING_FREQ_INTEGRAL_UNIT,
                description="Adjacent electron-fraction difference of the X-ray heating frequency integral.",
            ),
            "freq_int_ion_tbl_diff": Array(
                (x_int_NXHII, inputs.astro_params.N_STEP_TS),
                dtype=np.float64,
                unit=_IONIZATION_FREQ_INTEGRAL_UNIT,
                description="Adjacent electron-fraction difference of the X-ray ionization frequency integral.",
            ),
            "freq_int_lya_tbl_diff": Array(
                (x_int_NXHII, inputs.astro_params.N_STEP_TS),
                dtype=np.float64,
                unit=_LYA_FREQ_INTEGRAL_UNIT,
                description="Adjacent electron-fraction difference of the X-ray-induced Lyman-alpha frequency integral.",
            ),
            "inverse_diff": Array(
                (x_int_NXHII,),
                dtype=np.float32,
                unit=un.dimensionless_unscaled,
                description="Inverse electron-fraction interval for frequency-table interpolation.",
            ),
            "m_xHII_low_box": Array(
                shape,
                dtype=np.int32,
                unit=un.dimensionless_unscaled,
                description="Lower electron-fraction interpolation-table index.",
            ),
            "inverse_val_box": Array(
                shape,
                dtype=np.float32,
                unit=un.dimensionless_unscaled,
                description="Electron-fraction interpolation weight.",
            ),
            "filtered_sfrd_acg_for_lya": Array(
                shape,
                dtype=np.float32,
                unit=_SFR_DENSITY_UNIT,
                description="Shell-filtered comoving star-formation-rate density for Lyman-alpha from atomic-cooling galaxies.",
            ),
            "filtered_xray_emissivity": Array(
                shape,
                dtype=np.float32,
                unit=_XRAY_EMISSIVITY_UNIT,
                description="Shell-filtered comoving X-ray luminosity density.",
            ),
        }

        if inputs.astro_options.USE_MCGS:
            out["filtered_sfrd_mcg_for_lya"] = Array(
                shape,
                dtype=np.float32,
                unit=_SFR_DENSITY_UNIT,
                description="Shell-filtered comoving star-formation-rate density for Lyman-alpha from molecular-cooling galaxies.",
            )
            if inputs.astro_options.LYA_MULTIPLE_SCATTERING:
                out["filtered_sfrd_acg_for_lw"] = Array(
                    shape,
                    dtype=np.float32,
                    unit=_SFR_DENSITY_UNIT,
                    description="Shell-filtered comoving star-formation-rate density for Lyman-Werner from atomic-cooling galaxies.",
                )
                out["filtered_sfrd_mcg_for_lw"] = Array(
                    shape,
                    dtype=np.float32,
                    unit=_SFR_DENSITY_UNIT,
                    description="Shell-filtered comoving star-formation-rate density for Lyman-Werner from molecular-cooling galaxies.",
                )

        if inputs.astro_options.USE_LYA_HEATING:
            out["lya_flux_continuum_prefactor_acg"] = Array(
                (inputs.astro_params.N_STEP_TS,),
                dtype=np.float64,
                unit=_LYA_SPECTRUM_UNIT,
                description="Redshift-weighted Lyman-alpha continuum spectral factor for atomic-cooling galaxies.",
            )
            out["lya_flux_injected_prefactor_acg"] = Array(
                (inputs.astro_params.N_STEP_TS,),
                dtype=np.float64,
                unit=_LYA_SPECTRUM_UNIT,
                description="Redshift-weighted Lyman-alpha injected spectral factor for atomic-cooling galaxies.",
            )
        else:
            out["lya_flux_continuum_injected_prefactor_acg"] = Array(
                (inputs.astro_params.N_STEP_TS,),
                dtype=np.float64,
                unit=_LYA_SPECTRUM_UNIT,
                description="Redshift-weighted Lyman-alpha continuum plus injected spectral factor for atomic-cooling galaxies.",
            )

        if inputs.astro_options.USE_MCGS:
            out["lyw_flux_prefactor_acg"] = Array(
                (inputs.astro_params.N_STEP_TS,),
                dtype=np.float64,
                unit=un.dimensionless_unscaled,
                description="Redshift-weighted energy-integrated Lyman-Werner spectral factor for atomic-cooling galaxies.",
            )
            out["lyw_flux_prefactor_mcg"] = Array(
                (inputs.astro_params.N_STEP_TS,),
                dtype=np.float64,
                unit=un.dimensionless_unscaled,
                description="Redshift-weighted energy-integrated Lyman-Werner spectral factor for molecular-cooling galaxies.",
            )
            if inputs.astro_options.USE_LYA_HEATING:
                out["lya_flux_continuum_prefactor_mcg"] = Array(
                    (inputs.astro_params.N_STEP_TS,),
                    dtype=np.float64,
                    unit=_LYA_SPECTRUM_UNIT,
                    description="Redshift-weighted Lyman-alpha continuum spectral factor for molecular-cooling galaxies.",
                )
                out["lya_flux_injected_prefactor_mcg"] = Array(
                    (inputs.astro_params.N_STEP_TS,),
                    dtype=np.float64,
                    unit=_LYA_SPECTRUM_UNIT,
                    description="Redshift-weighted Lyman-alpha injected spectral factor for molecular-cooling galaxies.",
                )
            else:
                out["lya_flux_continuum_injected_prefactor_mcg"] = Array(
                    (inputs.astro_params.N_STEP_TS,),
                    dtype=np.float64,
                    unit=_LYA_SPECTRUM_UNIT,
                    description="Redshift-weighted Lyman-alpha continuum plus injected spectral factor for molecular-cooling galaxies.",
                )

        if inputs.astro_options.USE_MCGS:
            out["ave_log10_MturnLW"] = Array(
                (inputs.astro_params.N_STEP_TS,),
                dtype=np.float64,
                unit=un.dimensionless_unscaled,
                description="Mean log10(M_turn/M_sun) for molecular-cooling galaxies.",
            )

        return cls(
            inputs=inputs,
            redshift=redshift,
            **out,
            **kw,
        )

    def setup_shells(
        self,
        inputs: InputParameters,
        redshift: float,
    ) -> Self:
        """
        Set up shells information for a given redshift.

        Parameters
        ----------
        inputs : InputParameters
            The input parameters specifying the run.
        redshift : float
            The redshift at which to compute the radiation fields.
        """
        # set minimum R at cell size
        l_factor = (4 * np.pi / 3.0) ** (-1 / 3)
        if inputs.simulation_options.HII_DIM == 1:
            # If HII_DIM=1 (happens when we run_global_evolution), we take a typical cell size of 1.5Mpc,
            # just to for setting the z'' array (note that filtering won't be done on a box with a single cell)
            R_min = 1.5 * l_factor
        else:
            R_min = (
                inputs.simulation_options.BOX_LEN
                / inputs.simulation_options.HII_DIM
                * l_factor
            )
        # now we need to find the edges of the shells (comoving distance)
        cosmo_ap = inputs.cosmo_params.cosmo
        cmd_zp = cosmo_ap.comoving_distance(redshift)
        R_steps = np.arange(0, inputs.astro_params.N_STEP_TS)
        R_factor = (inputs.astro_params.R_MAX_TS / R_min) ** (
            R_steps / inputs.astro_params.N_STEP_TS
        )
        self.set("R_values", R_min * R_factor)
        cmd_edges = cmd_zp + self.R_values * un.Mpc  # comoving distance edges
        # Get the edges of the shells (redshift)
        zmin = z_at_value(cosmo_ap.comoving_distance, cmd_edges.min()).value
        zmax = z_at_value(cosmo_ap.comoving_distance, cmd_edges.max()).value
        zgrid = np.logspace(np.log10(zmin), np.log10(zmax), 100)
        dgrid = cosmo_ap.comoving_distance(zgrid)
        self.set("zpp_edges", np.interp(cmd_edges.value, dgrid.value, zgrid))
        # the `average` redshift of the shell is the average of the
        # inner and outer redshifts (following the C code)
        self.set(
            "zpp_avg",
            self.zpp_edges - np.diff(np.insert(self.zpp_edges, 0, redshift)) / 2,
        )
        return self

    def get_required_input_arrays(self, input_box: OutputStruct) -> list[str]:
        """Return all input arrays required to compute this object."""
        required = []
        if isinstance(input_box, TsBox):
            required += ["xray_ionised_fraction"]
        else:
            raise TypeError(
                f"{type(input_box)} is not an input required for RadiationFieldsSetup!"
            )

        return required

    def compute(
        self,
        *,
        redshift,
        previous_spin_temp: TsBox,
        allow_already_computed: bool = False,
    ):
        """Compute the function."""
        return self._compute(
            allow_already_computed,
            redshift,
            previous_spin_temp,
        )


@expose_arrays
@attrs.define(slots=False, kw_only=True)
class RadiationFields(OutputStructZ):
    """A class containing the radiation fields."""

    _meta = False
    _c_compute_function = lib.UpdateRadiationFields

    _xray_heating_rate = _arrayfield(optional=True)
    _xray_ionization_rate = _arrayfield()
    _xray_lya_flux = _arrayfield()
    _lya_flux_continuum_injected = _arrayfield(optional=True)
    _lyw_flux = _arrayfield(optional=True)
    _lya_flux_continuum = _arrayfield(optional=True)
    _lya_flux_injected = _arrayfield(optional=True)
    Q_HI: float = attrs.field(default=1.0)

    @classmethod
    def new(cls, inputs: InputParameters, redshift: float, **kw) -> Self:
        """Create a new RadiationFields instance with the given inputs.

        Parameters
        ----------
        inputs : InputParameters
            The input parameters defining the output struct.
        redshift : float
            The redshift at which to compute fields.

        Other Parameters
        ----------------
        All other parameters are passed through to the :class:`RadiationFields`
        constructor.
        """
        shape = (inputs.simulation_options.HII_DIM,) * 2 + (
            int(
                inputs.simulation_options.NON_CUBIC_FACTOR
                * inputs.simulation_options.HII_DIM
            ),
        )

        # TODO: the arrays below are defined as np.float64, but should be np.float32 - see https://github.com/21cmfast/21cmFAST/issues/744
        out = {
            "xray_ionization_rate": Array(
                shape,
                dtype=np.float64,
                unit=_XRAY_IONIZATION_RATE_UNIT,
                description="X-ray contribution to the electron-fraction time derivative.",
            ),
            "xray_lya_flux": Array(
                shape,
                dtype=np.float64,
                unit=_LYA_NUMBER_INTENSITY_UNIT,
                description="Lyman-alpha photon-number specific intensity from X-rays; photon counts are implicit.",
            ),
        }
        if inputs.astro_options.USE_MCGS:
            out["lyw_flux"] = Array(
                shape,
                dtype=np.float64,
                unit=_LW_INTENSITY_UNIT,
                description="Band-averaged Lyman-Werner specific energy intensity.",
            )

        if inputs.astro_options.USE_X_RAY_HEATING:
            out["xray_heating_rate"] = Array(
                shape,
                dtype=np.float64,
                unit=_XRAY_HEATING_RATE_UNIT,
                description="X-ray contribution to the gas-temperature time derivative.",
            )

        if inputs.astro_options.USE_LYA_HEATING:
            out["lya_flux_continuum"] = Array(
                shape,
                dtype=np.float64,
                unit=_LYA_NUMBER_INTENSITY_UNIT,
                description="Stellar Lyman-alpha continuum photon-number specific intensity; photon counts are implicit.",
            )
            out["lya_flux_injected"] = Array(
                shape,
                dtype=np.float64,
                unit=_LYA_NUMBER_INTENSITY_UNIT,
                description="Stellar Lyman-alpha injected photon-number specific intensity; photon counts are implicit.",
            )
        else:
            out["lya_flux_continuum_injected"] = Array(
                shape,
                dtype=np.float64,
                unit=_LYA_NUMBER_INTENSITY_UNIT,
                description="Stellar Lyman-alpha continuum plus injected photon-number specific intensity; photon counts are implicit.",
            )

        return cls(
            inputs=inputs,
            redshift=redshift,
            **out,
            **kw,
        )

    def get_required_input_arrays(self, input_box: OutputStruct) -> list[str]:
        """Return all input arrays required to compute this object."""
        required = []
        if isinstance(input_box, PerturbedField):
            required += ["density"]
        elif isinstance(input_box, TsBox):
            required += ["xray_ionised_fraction"]
        elif isinstance(input_box, EmissivityFields):
            required += ["sfrd_acg", "xray_emissivity"]
            if self.astro_options.USE_MCGS:
                required += ["sfrd_mcg"]
        elif isinstance(input_box, RadiationFieldsSetup):
            required += [
                "R_values",
                "zpp_avg",
                "zpp_edges",
                "freq_int_heat_tbl",
                "freq_int_ion_tbl",
                "freq_int_lya_tbl",
                "freq_int_heat_tbl_diff",
                "freq_int_ion_tbl_diff",
                "freq_int_lya_tbl_diff",
                "inverse_diff",
                "m_xHII_low_box",
                "inverse_val_box",
                "filtered_sfrd_acg_for_lya",
                "filtered_xray_emissivity",
            ]
            if self.astro_options.USE_MCGS:
                required += ["filtered_sfrd_mcg_for_lya"]
                if self.astro_options.LYA_MULTIPLE_SCATTERING:
                    required += ["filtered_sfrd_acg_for_lw", "filtered_sfrd_mcg_for_lw"]

            if self.astro_options.USE_LYA_HEATING:
                required += [
                    "lya_flux_continuum_prefactor_acg",
                    "lya_flux_injected_prefactor_acg",
                ]
            else:
                required += ["lya_flux_continuum_injected_prefactor_acg"]

            if self.astro_options.USE_MCGS:
                required += ["lyw_flux_prefactor_acg", "lyw_flux_prefactor_mcg"]
                if self.astro_options.USE_LYA_HEATING:
                    required += [
                        "lya_flux_continuum_prefactor_mcg",
                        "lya_flux_injected_prefactor_mcg",
                    ]
                else:
                    required += ["lya_flux_continuum_injected_prefactor_mcg"]

            if self.astro_options.USE_MCGS:
                required += ["ave_log10_MturnLW"]
        else:
            raise TypeError(
                f"{type(input_box)} is not an input required for RadiationFields!"
            )

        return required

    def compute(
        self,
        *,
        redshift,
        emissivity_fields: EmissivityFields,
        R_ct,
        R_star,
        perturbed_field: PerturbedField,
        previous_spin_temp: TsBox,
        rad_setup: RadiationFieldsSetup,
        allow_already_computed: bool = False,
    ):
        """Compute the function."""
        return self._compute(
            allow_already_computed,
            redshift,
            emissivity_fields,
            R_ct,
            R_star,
            perturbed_field,
            previous_spin_temp,
            rad_setup,
        )


@expose_arrays
@attrs.define(slots=False, kw_only=True)
class TsBox(OutputStructZ):
    """A class containing all spin temperature boxes."""

    _c_compute_function = lib.ComputeTsBox
    _meta = False

    _spin_temperature = _arrayfield()
    _xray_ionised_fraction = _arrayfield()
    _kinetic_temp_neutral = _arrayfield()
    _J_21_LW = _arrayfield(optional=True)
    Q_HI: float = attrs.field(default=1.0)

    @classmethod
    def new(cls, inputs: InputParameters, redshift: float, **kw) -> Self:
        """Create a new TsBox instance with the given inputs.

        Parameters
        ----------
        inputs : InputParameters
            The input parameters defining the output struct.
        redshift : float
            The redshift at which to compute fields.

        Other Parameters
        ----------------
        All other parameters are passed through to the :class:`TsBox`
        constructor.
        """
        shape = (inputs.simulation_options.HII_DIM,) * 2 + (
            int(
                inputs.simulation_options.NON_CUBIC_FACTOR
                * inputs.simulation_options.HII_DIM
            ),
        )
        out = {
            "spin_temperature": Array(
                shape,
                dtype=np.float32,
                unit=un.K,
                description="Hydrogen spin temperature.",
            ),
            "xray_ionised_fraction": Array(
                shape,
                dtype=np.float32,
                unit=un.dimensionless_unscaled,
                description="Residual and X-ray ionized fraction in the mostly neutral gas.",
            ),
            "kinetic_temp_neutral": Array(
                shape,
                dtype=np.float32,
                unit=un.K,
                description="Kinetic temperature of the mostly neutral gas.",
            ),
        }
        if inputs.astro_options.USE_MCGS:
            out["J_21_LW"] = Array(
                shape,
                dtype=np.float32,
                unit=_LW_INTENSITY_UNIT,
                description="Lyman-Werner specific intensity averaged over the LW band.",
            )

        return cls(inputs=inputs, redshift=redshift, **out, **kw)

    @cached_property
    def global_Ts(self):
        """Global (mean) spin temperature."""
        if not self.is_computed:
            raise AttributeError(
                "global_Ts is not defined until the ionization calculation has been performed"
            )
        else:
            return np.mean(self.get("spin_temperature"))

    @cached_property
    def global_Tk(self):
        """Global (mean) Tk."""
        if not self.is_computed:
            raise AttributeError(
                "global_Tk is not defined until the ionization calculation has been performed"
            )
        else:
            return np.mean(self.get("kinetic_temp_neutral"))

    @cached_property
    def global_x_e(self):
        """Global (mean) x_e."""
        if not self.is_computed:
            raise AttributeError(
                "global_x_e is not defined until the ionization calculation has been performed"
            )
        else:
            return np.mean(self.get("xray_ionised_fraction"))

    def get_required_input_arrays(self, input_box: OutputStruct) -> list[str]:
        """Return all input arrays required to compute this object."""
        required = []
        if isinstance(input_box, InitialConditions):
            if (
                self.matter_options.V_CB_MODEL == "FLUCTS"
                and self.astro_options.USE_MCGS
            ):
                required += ["lowres_vcb"]
        elif isinstance(input_box, PerturbedField):
            required += ["density"]
        elif isinstance(input_box, TsBox):
            required += [
                "kinetic_temp_neutral",
                "xray_ionised_fraction",
                "spin_temperature",
            ]
            if self.astro_options.USE_MCGS:
                required += ["J_21_LW"]
        elif isinstance(input_box, RadiationFields):
            required += [
                "xray_ionization_rate",
                "xray_lya_flux",
            ]
            if self.astro_options.USE_X_RAY_HEATING:
                required += ["xray_heating_rate"]
            if self.astro_options.USE_MCGS:
                required += ["lyw_flux"]
            if self.astro_options.USE_LYA_HEATING:
                required += ["lya_flux_continuum", "lya_flux_injected"]
            else:
                required += ["lya_flux_continuum_injected"]
        else:
            raise TypeError(f"{type(input_box)} is not an input required for TsBox!")

        return required

    def compute(
        self,
        *,
        perturbed_field: PerturbedField,
        radiation_fields: RadiationFields,
        prev_spin_temp: TsBox,
        ics: InitialConditions,
        allow_already_computed: bool = False,
    ):
        """Compute the function."""
        return self._compute(
            allow_already_computed,
            self.redshift,
            prev_spin_temp.redshift,
            perturbed_field,
            radiation_fields,
            prev_spin_temp,
            ics,
        )


@expose_arrays
@attrs.define(slots=False, kw_only=True)
class IonizedBox(OutputStructZ):
    """A class containing all ionized boxes."""

    _meta = False
    _c_compute_function = lib.ComputeIonizedBox

    _neutral_fraction = _arrayfield()
    _ionisation_rate_G12 = _arrayfield()
    _z_reion = _arrayfield()
    _mean_free_path = _arrayfield(optional=True)
    _cumulative_recombinations = _arrayfield(optional=True)
    _kinetic_temperature = _arrayfield(optional=True)
    _nion_conditional_filtered_acg = _arrayfield(optional=True)
    _nion_conditional_filtered_mcg = _arrayfield(optional=True)
    log10_mturn_ave_acg: float = attrs.field(default=None)
    log10_mturn_ave_mcg: float = attrs.field(default=None)
    nion_unconditional_acg: float = attrs.field(default=None)
    nion_unconditional_mcg: float = attrs.field(default=None)

    @classmethod
    def new(cls, inputs, redshift: float, **kw) -> Self:
        """Create a new IonizedBox instance with the given inputs.

        Parameters
        ----------
        inputs : InputParameters
            The input parameters defining the output struct.
        redshift : float
            The redshift at which to compute fields.

        Other Parameters
        ----------------
        All other parameters are passed through to the :class:`IonizedBox`
        constructor.
        """
        if (
            inputs.astro_options.USE_MCGS
            and not inputs.matter_options.lagrangian_source_grid
            and inputs.simulation_options.HII_DIM > 1
        ):
            n_filtering = (
                int(
                    np.log(
                        min(
                            inputs.astro_params.R_BUBBLE_MAX,
                            0.620350491 * inputs.simulation_options.BOX_LEN,
                        )
                        / max(
                            inputs.astro_params.R_BUBBLE_MIN,
                            0.620350491
                            * inputs.simulation_options.BOX_LEN
                            / inputs.simulation_options.HII_DIM,
                        )
                    )
                    / np.log(inputs.astro_params.DELTA_R_HII_FACTOR)
                )
                + 1
            )
        else:
            n_filtering = 1

        shape = (inputs.simulation_options.HII_DIM,) * 2 + (
            int(
                inputs.simulation_options.NON_CUBIC_FACTOR
                * inputs.simulation_options.HII_DIM
            ),
        )
        filter_shape = (n_filtering, *shape)

        out = {
            "neutral_fraction": Array(
                shape,
                initfunc=np.ones,
                dtype=np.float32,
                unit=un.dimensionless_unscaled,
                description="Neutral hydrogen fraction.",
            ),
            "ionisation_rate_G12": Array(
                shape,
                dtype=np.float32,
                unit=_IONISATION_RATE_UNIT,
                description=(
                    "Hydrogen photoionization-rate estimate at a filter-scale barrier "
                    "crossing with recombinations enabled; zero when unrecorded."
                ),
            ),
            "z_reion": Array(
                shape,
                dtype=np.float32,
                unit=un.dimensionless_unscaled,
                description=(
                    "Redshift at which the cell was ionized; "
                    "-1 when no value is recorded."
                ),
            ),
        }

        if not inputs.matter_options.MINIMIZE_MEMORY:
            out["kinetic_temperature"] = Array(
                shape,
                dtype=np.float32,
                unit=un.K,
                description="Gas kinetic temperature, including ionized regions.",
            )
            if inputs.astro_options.RECOMB_MODEL != "none":
                out["mean_free_path"] = Array(
                    shape,
                    dtype=np.float32,
                    unit=un.Mpc,
                    description=(
                        "Comoving filter radius used as the mean free path in the "
                        "photoionization-rate estimate; zero when unrecorded "
                        "(known limitation tracked in issue #516)."
                    ),
                )

        if inputs.astro_options.RECOMB_MODEL in ("homogeneous", "inhomogeneous"):
            out["cumulative_recombinations"] = Array(
                (1, 1, 1)
                if inputs.astro_options.RECOMB_MODEL == "homogeneous"
                else shape,
                dtype=np.float32,
                unit=un.dimensionless_unscaled,
                description="Cumulative recombination count per baryon.",
            )

        if not inputs.matter_options.lagrangian_source_grid:
            out["nion_conditional_filtered_acg"] = Array(
                filter_shape,
                dtype=np.float32,
                unit=un.dimensionless_unscaled,
                description=(
                    "Internal conditional ionizing-photon state per baryon from atomic "
                    "cooling galaxies, before normalization to the global mean."
                ),
            )

            if inputs.astro_options.USE_MCGS:
                out["nion_conditional_filtered_mcg"] = Array(
                    filter_shape,
                    dtype=np.float32,
                    unit=un.dimensionless_unscaled,
                    description=(
                        "Internal conditional ionizing-photon state per baryon from molecular "
                        "cooling galaxies, before normalization to the global mean."
                    ),
                )

        return cls(inputs=inputs, redshift=redshift, **out, **kw)

    @cached_property
    def global_xH(self):
        """Global (mean) neutral fraction."""
        if not self.is_computed:
            raise AttributeError(
                "global_xH is not defined until the ionization calculation has been performed"
            )
        else:
            return np.mean(self.get("neutral_fraction"))

    def get_required_input_arrays(self, input_box: OutputStruct) -> list[str]:
        """Return all input arrays required to compute this object."""
        required = []
        if isinstance(input_box, InitialConditions):
            if (
                self.matter_options.V_CB_MODEL == "FLUCTS"
                and self.astro_options.USE_MCGS
            ):
                required += ["lowres_vcb"]
        elif isinstance(input_box, PerturbedField):
            required += ["density"]
        elif isinstance(input_box, TsBox):
            required += ["kinetic_temp_neutral", "xray_ionised_fraction"]
            if self.astro_options.USE_MCGS:
                required += ["J_21_LW"]
        elif isinstance(input_box, IonizedBox):
            required += ["z_reion", "ionisation_rate_G12"]
            if self.astro_options.RECOMB_MODEL != "none":
                required += [
                    "cumulative_recombinations",
                ]
            if (
                self.astro_options.USE_MCGS
                and not self.matter_options.lagrangian_source_grid
            ):
                required += [
                    "nion_conditional_filtered_acg",
                    "nion_conditional_filtered_mcg",
                ]
        elif isinstance(input_box, EmissivityFields):
            if self.matter_options.lagrangian_source_grid:
                required += ["n_ion"]
                if self.astro_options.RECOMB_MODEL != "none":
                    required += ["fesc_weighted_sfrd"]
        else:
            # Kept as ValueError (not TypeError): part of the public API contract,
            # asserted verbatim by
            # tests/test_output_structs.py::test_bad_required_array.
            raise ValueError(  # noqa: TRY004
                f"{type(input_box)} is not an input required for IonizedBox!"
            )

        return required

    def compute(
        self,
        *,
        perturbed_field: PerturbedField,
        prev_perturbed_field: PerturbedField,
        prev_ionize_box: IonizedBox,
        spin_temp: TsBox,
        emissivity_fields: EmissivityFields,
        ics: InitialConditions,
        allow_already_computed: bool = False,
    ):
        """Compute the function."""
        return self._compute(
            allow_already_computed,
            self.redshift,
            prev_perturbed_field.redshift,
            perturbed_field,
            prev_perturbed_field,
            prev_ionize_box,
            spin_temp,
            emissivity_fields,
            ics,
        )

    @property
    def log10_Mturnover_ave(self) -> float:
        """The average log10 of the turnover mass for ACGs.

        This property is deprecated and will be removed in a future version.
        Please use `log10_mturn_ave_acg` directly instead.
        """
        warnings.warn(
            deprecation.DeprecatedWarning(
                "log10_Mturnover_ave",
                deprecated_in="4.3.0",
                removed_in="5.0.0",
                details="log10_Mturnover_ave is deprecated and will be removed in a future version. "
                "Please use log10_mturn_ave_acg directly instead.",
            ),
            stacklevel=2,
        )
        return self.log10_mturn_ave_acg

    @property
    def log10_Mturnover_MINI_ave(self) -> float:
        """The average log10 of the turnover mass for MCGs.

        This property is deprecated and will be removed in a future version.
        Please use `log10_mturn_ave_mcg` directly instead.
        """
        warnings.warn(
            deprecation.DeprecatedWarning(
                "log10_Mturnover_MINI_ave",
                deprecated_in="4.3.0",
                removed_in="5.0.0",
                details="log10_Mturnover_MINI_ave is deprecated and will be removed in a future version. "
                "Please use log10_mturn_ave_mcg directly instead.",
            ),
            stacklevel=2,
        )
        return self.log10_mturn_ave_mcg


@expose_arrays
@attrs.define(slots=False, kw_only=True)
class BrightnessTemp(OutputStructZ):
    """A class containing the brightness temperature box."""

    _c_compute_function = lib.ComputeBrightnessTemp

    _meta = False
    _brightness_temp = _arrayfield()
    _tau_21 = _arrayfield(optional=True)

    @classmethod
    def new(cls, inputs: InputParameters, redshift: float, **kw) -> Self:
        """Create a new BrightnessTemp instance with the given inputs.

        Parameters
        ----------
        inputs : InputParameters
            The input parameters defining the output struct.
        redshift : float
            The redshift at which to compute fields.

        Other Parameters
        ----------------
        All other parameters are passed through to the :class:`BrightnessTemp`
        constructor.
        """
        shape = (inputs.simulation_options.HII_DIM,) * 2 + (
            int(
                inputs.simulation_options.NON_CUBIC_FACTOR
                * inputs.simulation_options.HII_DIM
            ),
        )

        out = {
            "brightness_temp": Array(
                shape,
                dtype=np.float32,
                unit=un.mK,
                description="21-cm brightness temperature contrast.",
            )
        }
        if inputs.astro_options.USE_TS_FLUCT:
            out["tau_21"] = Array(
                shape,
                dtype=np.float32,
                unit=un.dimensionless_unscaled,
                description="21-cm optical depth.",
            )

        return cls(
            inputs=inputs,
            redshift=redshift,
            **out,
            **kw,
        )

    @cached_property
    def global_Tb(self):
        """Global (mean) brightness temperature."""
        if not self.is_computed:
            raise AttributeError(
                "global_Tb is not defined until the ionization calculation has been performed"
            )
        else:
            return np.mean(self.get("brightness_temp"))

    def get_required_input_arrays(self, input_box: OutputStruct) -> list[str]:
        """Return all input arrays required to compute this object."""
        required = []
        if isinstance(input_box, PerturbedField):
            required += ["density"]
        elif isinstance(input_box, TsBox):
            required += ["spin_temperature"]
        elif isinstance(input_box, IonizedBox):
            required += ["neutral_fraction"]
        else:
            # Kept as ValueError (not TypeError): part of the public API contract,
            # asserted verbatim by
            # tests/test_output_structs.py::test_bad_required_array.
            raise ValueError(  # noqa: TRY004
                f"{type(input_box)} is not an input required for BrightnessTemp!"
            )

        return required

    def compute(
        self,
        *,
        spin_temp: TsBox,
        ionized_box: IonizedBox,
        perturbed_field: PerturbedField,
        allow_already_computed: bool = False,
    ):
        """Compute the function."""
        return self._compute(
            allow_already_computed,
            self.redshift,
            spin_temp,
            ionized_box,
            perturbed_field,
        )
