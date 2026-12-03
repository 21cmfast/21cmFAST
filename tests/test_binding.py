"""Tests of the nanobind binding of the C library (py21cmfast.c_21cmfast)."""

import re
from pathlib import Path

import py21cmfast.c_21cmfast as lib
import pytest

C_SOURCE = Path(__file__).parents[1] / "src" / "py21cmfast" / "src"


def _read_header(name: str) -> str:
    """Return a C header of the package without its comments."""
    path = C_SOURCE / name
    if not path.exists():
        pytest.skip(f"the C sources are not available ({path})")
    text = re.sub(r"/\*.*?\*/", "", path.read_text(), flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


def c_function_prototypes() -> dict[str, str]:
    """Map each function declared for Python to its C return type.

    _functionprototypes_wrapper.h declares the C functions meant to be called from
    Python (it was CFFI's list of them), and the binding must provide each one.
    """
    prototypes = {}
    for statement in _read_header("_functionprototypes_wrapper.h").split(";"):
        match = re.fullmatch(
            r"\s*(?P<type>[A-Za-z_][\w\s]*?[\s*]+)(?P<name>[A-Za-z_]\w*)\s*\(.*\)\s*",
            statement,
            flags=re.DOTALL,
        )
        if match:
            prototypes[match["name"]] = " ".join(match["type"].split())
    return prototypes


def test_function_prototypes_are_read():
    """The prototype reader finds the functions the other tests rely on."""
    prototypes = c_function_prototypes()
    assert prototypes["ComputeInitialConditions"] == "int"
    assert prototypes["adjust_redshifts_for_photoncons"] == "void"
    assert prototypes["ComputeTau"] == "float"
    assert prototypes["compute_mturns"] == "void"


def test_status_codes_reach_python():
    """Every C function that returns a status code returns it through the binding.

    The Python wrappers turn a non-zero status into the matching py21cmfast exception,
    so a binding that dropped the status would hide C errors; passing its None on to
    _process_exitcode also logged a false "Error code None".
    """
    status_functions = [
        name for name, kind in c_function_prototypes().items() if kind == "int"
    ]
    assert len(status_functions) > 10
    dropped = [
        name
        for name in status_functions
        if hasattr(lib, name)
        and not getattr(lib, name).__nb_signature__[0][0].endswith("-> int")
    ]
    assert not dropped, f"these bindings do not return the C status code: {dropped}"
