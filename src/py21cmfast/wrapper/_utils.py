"""Utilities that help with wrapping various C structures."""

import logging
import re

import numpy as np

import py21cmfast.c_21cmfast as lib

from .exceptions import _process_exitcode

logger = logging.getLogger(__name__)


def _nanobind_initialise_return_value(arg_string, out_shape=(1,)):
    """Return a zero-initialised object of the correct type given a nanobind signature.

    Currently only works with wrapped structures or numpy arrays.
    """
    # If it's a wrapped class, return the class
    if "py21cmfast.c_21cmfast." in arg_string:
        return getattr(lib, arg_string.split("py21cmfast.c_21cmfast.")[-1].strip())()

    # An array is written as, for example, "ndarray[dtype=float64, order='C', device='cpu']"
    dtype = re.search(r"\bdtype=(\w+)", arg_string)
    if "ndarray" in arg_string and dtype:
        return np.zeros(out_shape, dtype=getattr(np, dtype[1]))

    raise ValueError(
        f"Cannot create a zero-initialised object of type {arg_string}, "
        "as it is not a pointer, array or class. Please check the function signature."
    )


def _last_argument_type(fnc) -> str:
    """Return the type of the last argument in the nanobind signature of a function.

    The signature reads 'def name(arg0: type0, ..., argN: typeN) -> returntype', with a
    final '/' among the arguments when they have no names; an array type contains commas
    of its own, as in 'ndarray[dtype=float64, order='C', device='cpu']'.
    """
    signature = fnc.__nb_signature__[0][0]
    arguments = signature[signature.index("(") + 1 : signature.rindex(") ->")]
    depth, start, parts = 0, 0, []
    for i, char in enumerate(arguments):
        depth += {"[": 1, "]": -1}.get(char, 0)
        if char == "," and depth == 0:
            parts.append(arguments[start:i])
            start = i + 1
    parts.append(arguments[start:])
    parts = [part.strip() for part in parts if part.strip() not in ("", "/", "*")]
    return parts[-1].split(":", 1)[1].strip()


def _call_c_simple(fnc, *args):
    """Call a simple C function that just returns an object.

    Assumes that the last argument is a pointer to an object that will be filled in by the C function.
    This argument is initialised here and returned.
    """
    # NOTE: This uses the default return size == 1 for arrays
    result = _nanobind_initialise_return_value(_last_argument_type(fnc))
    status = fnc(*args, result)
    _process_exitcode(status, fnc, args)
    return result


def camel_to_snake(word: str, depublicize: bool = False):
    """Convert came case to snake case."""
    word = "".join(f"_{i.lower()}" if i.isupper() else i for i in word)

    if not depublicize:
        word = word.lstrip("_")

    return word


def snake_to_camel(word: str, publicize: bool = True):
    """Convert snake case to camel case."""
    if "_" not in word:
        return word

    if publicize:
        word = word.lstrip("_")
    return "".join(x.capitalize() or "_" for x in word.split("_"))


def get_all_subclasses(cls):
    """Get a list of all subclasses of a given class, recursively."""
    all_subclasses = []

    for subclass in cls.__subclasses__():
        all_subclasses.append(subclass)
        all_subclasses.extend(get_all_subclasses(subclass))

    return all_subclasses


def float_to_string_precision(x, n):
    """Print out a standard float number at a given number of significant digits.

    Code here: https://stackoverflow.com/a/48812729
    """
    return f"{float(f'{x:.{int(n)}g}'):g}"
