"""Tests of the nanobind binding of the C library (py21cmfast.c_21cmfast)."""

import ast
import re
import threading
import time
from pathlib import Path

import attrs
import numpy as np
import py21cmfast.c_21cmfast as lib
import pytest

import py21cmfast as p21c
from py21cmfast import (
    AstroOptions,
    AstroParams,
    CosmoParams,
    MatterOptions,
    SimulationOptions,
)
from py21cmfast.drivers._global_initialization import init_c_state
from py21cmfast.wrapper.outputs import _ALL_OUTPUT_STRUCTS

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


def c_struct_fields() -> dict[str, dict[str, str]]:
    """Map each C struct shared with Python to its fields and their kinds.

    The kind of a field is "value" for a number or flag, "pointer" for an array or
    another struct, and "string" for a character array.
    """
    structs = {}
    for header in ("_inputparams_wrapper.h", "_outputstructs_wrapper.h"):
        for match in re.finditer(
            r"typedef\s+struct\s+\w+\s*\{(?P<body>.*?)\}\s*(?P<name>\w+)\s*;",
            _read_header(header),
            flags=re.DOTALL,
        ):
            fields = {}
            for declaration in match["body"].split(";"):
                declaration = " ".join(declaration.split())
                if not declaration:
                    continue
                # "float *a, *b" declares two pointers: the type precedes the first name.
                first, *others = declaration.split(",")
                first = re.fullmatch(r".+?([\s*]+\w+\s*(\[[^\]]*\])?)", first)[1]
                for declarator in (first, *others):
                    field = re.fullmatch(
                        r"\s*(\**)\s*(\w+)\s*(\[[^\]]*\])?\s*", declarator
                    )
                    kind = "pointer" if field[1] else "string" if field[3] else "value"
                    fields[field[2]] = kind
            structs[match["name"]] = fields
    return structs


def bound_fields(struct) -> dict[str, str]:
    """Map each field the binding exposes for a C struct to the way it exposes it.

    A number or flag is an attribute ("value"), an array or struct has a setter
    ("pointer"), and a character array has a getter and a setter ("string").
    """
    names = [name for name in dir(struct) if not name.startswith("__")]
    fields = {}
    for name in names:
        if name.startswith("set_"):
            field = name[4:]
            fields[field] = "string" if f"get_{field}" in names else "pointer"
        elif name.startswith("get_"):
            fields.setdefault(name[4:], "getter without a setter")
        elif callable(getattr(struct, name)):
            fields[name] = "method"
        else:
            fields[name] = "value"
    return fields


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


def _readonly(array):
    array.flags.writeable = False
    return array


class TestArrays:
    """Arrays handed to C must be C-contiguous, in CPU memory and of the exact dtype.

    C reads a bare pointer in C order, so an array of any other layout or type would
    be misread, and a converted copy would leave C writing into, or a struct pointing
    at, a temporary. CFFI refused such arrays; the binding must too.
    """

    def test_setter_accepts_matching_array(self):
        """A setter takes an array that matches its field."""
        lib.InitialConditions().set_lowres_density(np.zeros((4, 4, 4), dtype="f4"))

    @pytest.mark.parametrize(
        "array",
        [
            np.zeros((4, 4, 5), dtype="f4").T,
            np.zeros(64, dtype="f4")[::-1],
            np.zeros(128, dtype="f4")[::2],
            np.zeros(64, dtype="f8"),
            np.zeros(64, dtype="i4"),
            _readonly(np.zeros(64, dtype="f4")),
        ],
        ids=["transposed", "reversed", "strided", "float64", "int32", "read-only"],
    )
    def test_setter_refuses_mismatched_array(self, array):
        """A setter refuses any other layout or type, and read-only memory."""
        with pytest.raises(TypeError):
            lib.InitialConditions().set_lowres_density(array)

    @pytest.mark.parametrize(
        "answer",
        [np.zeros(1, dtype="f4"), np.zeros(3, dtype="f8")[::2]],
        ids=["float32", "strided"],
    )
    def test_output_refuses_mismatched_array(self, answer):
        """An output array of another type or layout is refused.

        With conversion allowed, C wrote its answer into a temporary copy and the call
        reported success with the caller's array untouched.
        """
        with pytest.raises(TypeError):
            lib.FunctionThatCatches(True, True, answer)

    def test_input_may_be_read_only(self, tiny_inputs):
        """C only reads its input arrays, so read-only ones are accepted, as under CFFI."""

        @init_c_state(broadcast_inputs=True)
        def filtered(*, inputs, box):
            out = np.zeros(box.shape, dtype="f8")
            status = lib.test_filter(box, 2.0, 0.0, 0.0, 0, out)
            return status, out

        dim = tiny_inputs.simulation_options.HII_DIM
        box = np.random.default_rng(1).random((dim,) * 3, dtype="f4")
        status, out = filtered(inputs=tiny_inputs, box=_readonly(box.copy()))
        assert status == 0
        assert np.array_equal(out, filtered(inputs=tiny_inputs, box=box)[1])

    def test_transposed_field_is_refused(self, tiny_inputs):
        """A transposed initial density raises ValueError, as it did under CFFI."""
        dim = tiny_inputs.simulation_options.DIM
        field = np.zeros((dim, dim, dim), dtype="f4")
        with pytest.raises(ValueError, match="not C-contiguous"):
            p21c.compute_initial_conditions(
                inputs=tiny_inputs, initial_density=field.T, write=False
            )


@pytest.mark.parametrize(
    "probabilities",
    [np.zeros(4), np.zeros((2, 3)), np.zeros(())],
    ids=["longer", "2-D", "0-D"],
)
def test_array_sizes_are_checked(probabilities):
    """Arrays whose numbers of elements do not match raise ValueError before C runs.

    The C functions read flat arrays, so only the number of elements matters; the
    binding used to read dimensions that an array might not have.
    """
    with pytest.raises(ValueError, match="probabilities has"):
        lib.get_halomass_at_probability(
            10.0, -1.0, np.zeros(3), probabilities, np.zeros(3)
        )


def test_long_c_call_lets_other_threads_run():
    """Other Python threads keep running during a long C call, as they did under CFFI.

    test_dft_cube repeats an FFT as often as it is asked to. It sets OpenMP to one
    thread, which does not carry over: every OpenMP region in the C code either names
    its thread count or follows a call that sets it.
    """
    assert lib.test_dft_cube(32, 1, 1) == 0  # the first call sets FFTW up
    start = time.perf_counter()
    assert lib.test_dft_cube(32, 1, 50) == 0
    per_repeat = (time.perf_counter() - start) / 50
    repeats = max(50, int(0.3 / max(per_repeat, 1e-6)))

    stop = threading.Event()
    ticks = []

    def tick():
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.002)

    thread = threading.Thread(target=tick, daemon=True)
    thread.start()
    while not ticks:
        time.sleep(0.001)

    start = time.perf_counter()
    status = lib.test_dft_cube(32, 1, repeats)
    end = time.perf_counter()
    stop.set()
    thread.join()

    assert status == 0
    during = [t for t in ticks if start < t < end]
    # A thread holding the GIL for the whole call would allow one or two ticks at most.
    assert len(during) > 10, f"{len(during)} ticks during a {end - start:.2f} s C call"


def test_lib_alias():
    """``from py21cmfast.c_21cmfast import lib`` still reaches the C functions.

    Under CFFI the functions lived in ``c_21cmfast.lib``, and code outside the package
    imports them from there.
    """
    from py21cmfast.c_21cmfast import lib as alias

    assert alias is lib
    assert alias.ComputeInitialConditions is lib.ComputeInitialConditions


def test_struct_fields_are_read():
    """The struct reader finds the kinds of field the other tests rely on."""
    structs = c_struct_fields()
    assert structs["InitialConditions"]["lowres_vx"] == "pointer"
    assert structs["HaloCatalog"]["n_halos"] == "value"
    assert structs["ConfigSettings"]["wisdoms_path"] == "string"
    assert structs["CosmoTables"]["transfer_density"] == "pointer"


def test_c_struct_fields_are_bound():
    """The binding exposes every field of each C struct shared with Python, and no other.

    A field that the binding leaves out is never set from Python, so C sees zero.
    """
    differ = {}
    for name, fields in c_struct_fields().items():
        bound = bound_fields(getattr(lib, name)())
        if bound != fields:
            differ[name] = {
                field: (fields.get(field, "absent"), bound.get(field, "absent"))
                for field in sorted(set(fields) | set(bound))
                if fields.get(field) != bound.get(field)
            }
    assert not differ, f"(C header, binding) for each field that differs: {differ}"


@pytest.mark.parametrize(
    "struct", [SimulationOptions, MatterOptions, CosmoParams, AstroParams, AstroOptions]
)
def test_input_struct_gives_c_every_field(struct):
    """An input struct gives C a value for each field of its C struct."""
    assert set(struct().cdict) == set(c_struct_fields()[struct.__name__])


@pytest.mark.parametrize("name", sorted(_ALL_OUTPUT_STRUCTS))
def test_output_struct_declares_every_field(name):
    """An output struct has an Array for each array field of its C struct, and no other.

    It also has an attribute for each of the struct's other fields, which carry
    numbers to and from C.
    """
    struct = _ALL_OUTPUT_STRUCTS[name]
    fields = c_struct_fields()[name]
    pointers = {field for field, kind in fields.items() if kind == "pointer"}
    values = {field for field, kind in fields.items() if kind == "value"}
    assert set(struct._array_field_names) == pointers
    assert values <= {field.name for field in attrs.fields(struct)} | set(dir(struct))


def test_c_functions_are_bound():
    """The module exports every C function declared for Python."""
    missing = sorted(set(c_function_prototypes()) - set(dir(lib)))
    assert not missing, (
        f"declared in _functionprototypes_wrapper.h, not bound: {missing}"
    )


# Names the package looks up on the C module that it can never reach.
UNREACHABLE = {
    # OutputStruct._remove_array frees an array allocated by C, but no array is ever
    # marked as allocated by C (ArrayState.c_memory is never set), and under nanobind
    # NumPy owns every array.
    "free",
}


def _names_of_c_module(tree: ast.Module) -> set[str]:
    """Return the names under which a module imports the C module."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {
                alias.asname
                for alias in node.names
                if alias.name == "py21cmfast.c_21cmfast" and alias.asname
            }
        elif isinstance(node, ast.ImportFrom):
            from_c = (node.module or "").endswith("c_21cmfast")
            names |= {
                alias.asname or alias.name
                for alias in node.names
                if alias.name == "c_21cmfast" or (from_c and alias.name == "lib")
            }
    return names


def test_package_uses_only_bound_names():
    """Every name the package looks up on the C module is exported by it."""
    package = Path(p21c.__file__).parent
    missing = {}
    for path in sorted(package.rglob("*.py")):
        tree = ast.parse(path.read_text())
        names = _names_of_c_module(tree)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in names
                and not hasattr(lib, node.attr)
                and node.attr not in UNREACHABLE
            ):
                missing.setdefault(str(path.relative_to(package)), set()).add(node.attr)
    assert not missing, f"looked up on the C module but not exported: {missing}"


def test_last_argument_type_reads_several_arguments():
    """The signature reader finds the last argument's type among several arguments.

    An array type contains commas of its own, so the arguments may be split only at
    commas outside the brackets.
    """
    from py21cmfast.wrapper._utils import _last_argument_type

    assert _last_argument_type(lib.ComputeTau) == "float"
    assert _last_argument_type(lib.compute_mturns) == "float"
    assert _last_argument_type(lib.get_sigma).startswith("ndarray[dtype=float64")
    assert _last_argument_type(lib.ComputeZstart_PhotonCons).startswith(
        "ndarray[dtype=float64"
    )


def test_exposing_an_array_without_a_c_field_raises():
    """An output struct refuses an array for which the C struct has no setter."""
    from py21cmfast.wrapper.arrays import Array
    from py21cmfast.wrapper.structs import StructWrapper

    struct = StructWrapper("InitialConditions")
    array = Array(shape=(2, 2, 2)).initialize()
    with pytest.raises(TypeError, match="no setter found"):
        struct.expose_to_c(array, "not_a_field")


def test_struct_instance_refuses_unknown_attributes():
    """Setting a name that the C struct lacks raises, instead of being kept in Python only."""
    from py21cmfast.wrapper.structs import StructInstanceWrapper

    settings = StructInstanceWrapper(lib.get_config_settings())
    with pytest.raises(AttributeError, match="not_a_setting"):
        settings.not_a_setting = 1
