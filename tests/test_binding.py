"""Tests of the nanobind binding of the C library (py21cmfast.c_21cmfast)."""

import re
import threading
import time
from pathlib import Path

import numpy as np
import py21cmfast.c_21cmfast as lib
import pytest

import py21cmfast as p21c
from py21cmfast.drivers._global_initialization import init_c_state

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
