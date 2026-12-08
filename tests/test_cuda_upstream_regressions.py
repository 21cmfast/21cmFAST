"""Regression tests for historical upstream PR #670 GPU failures on 21cmFAST v4.3.2."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from powerbox import get_power
from py21cmfast.c_21cmfast import ffi, lib

import py21cmfast as p21

requires_cuda_runtime = pytest.mark.skipif(
    lib.p21_cuda_is_compiled() == 0 or lib.p21_cuda_is_available() == 0,
    reason="Native CUDA runtime is not compiled or no CUDA device is available.",
)


def _get_stats() -> Any:
    stats = ffi.new("P21CudaStats *")
    lib.p21_cuda_get_stats(stats)
    return stats


def _local_extrema_indices(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Match tests/test_global_evolution.py sign-change extrema detector."""
    sign_changes = np.diff(np.sign(np.diff(y)))
    maxima = np.where(sign_changes < 0)[0]
    minima = np.where(sign_changes > 0)[0]
    return maxima, minima


def _make_3d_evolution_inputs(
    *,
    source_model: str,
    minimize_memory: bool = False,
    dim: int = 48,
    hii_dim: int = 16,
    box_len: float = 150.0,
    seed: int = 1234,
) -> p21.InputParameters:
    base = p21.InputParameters.from_template(
        ["park19", "tiny"],
        random_seed=seed,
    ).with_logspaced_redshifts(zmin=5.5, zmax=35.0, step=1.08)
    extra: dict[str, Any] = {}
    if source_model == "CONST-ION-EFF":
        extra["HII_EFF_FACTOR"] = 30.0
    return base.evolve_input_structs(
        DIM=dim,
        HII_DIM=hii_dim,
        HIRES_TO_LOWRES_FACTOR=None,
        BOX_LEN=box_len,
        N_THREADS=2,
        SOURCE_MODEL=source_model,
        MINIMIZE_MEMORY=minimize_memory,
        USE_TS_FLUCT=True,
        Z_HEAT_MAX=35.0,
        R_BUBBLE_MAX=50.0,
        **extra,
    )


@pytest.mark.parametrize("source_model", ["L-INTEGRAL", "E-INTEGRAL"])
def test_ported_v42_minimize_memory_on_global_evolution(source_model: str) -> None:
    """Ported v4.2 test_minimize_memory_on_global_evolution (note: HII_DIM=1 falls back to CPU)."""
    inputs = p21.InputParameters.from_template(
        ["park19", "tiny"],
        random_seed=1234,
        MINIMIZE_MEMORY=False,
        SOURCE_MODEL=source_model,
        R_BUBBLE_MAX=50.0,
    )
    inputs_minmem = inputs.evolve_input_structs(MINIMIZE_MEMORY=True)

    ge = p21.run_global_evolution(inputs=inputs)
    ge_minmem = p21.run_global_evolution(inputs=inputs_minmem)

    np.testing.assert_allclose(
        ge.quantities["brightness_temp"],
        ge_minmem.quantities["brightness_temp"],
        rtol=0.0,
        atol=0.1,
    )


@requires_cuda_runtime
def test_pr670_3d_minimize_memory_e_integral(tmp_path: Path) -> None:
    """3D GPU-dispatched equivalent of test_minimize_memory_on_global_evolution[E-INTEGRAL]."""
    inputs_off = _make_3d_evolution_inputs(
        source_model="E-INTEGRAL", minimize_memory=False, seed=1234
    )
    inputs_on = inputs_off.evolve_input_structs(MINIMIZE_MEMORY=True)
    lc_spec = p21.RectilinearLightconer.between_redshifts(
        min_redshift=6.0,
        max_redshift=25.0,
        quantities=("brightness_temp", "neutral_fraction", "spin_temperature"),
        resolution=inputs_off.simulation_options.cell_size,
    )

    def _run(
        inputs: p21.InputParameters, use_cuda: bool, tag: str
    ) -> tuple[p21.LightCone, Any]:
        lib.p21_cuda_reset_stats()
        with p21.config.use(USE_CUDA=use_cuda, direc=str(tmp_path / tag)):
            cone = p21.run_lightcone(
                inputs=inputs, lightconer=lc_spec, regenerate=True, write=False
            )
            return cone, _get_stats()

    cpu_off, _ = _run(inputs_off, False, "cpu_off")
    cpu_on, _ = _run(inputs_on, False, "cpu_on")
    gpu_off, st_off = _run(inputs_off, True, "gpu_off")
    gpu_on, st_on = _run(inputs_on, True, "gpu_on")

    n_nodes = len(inputs_off.node_redshifts)
    for st in (st_off, st_on):
        assert st.ic_runs == 1
        assert st.perturb_runs == n_nodes
        assert st.emissivity_runs == n_nodes
        assert st.spin_temp_runs == n_nodes
        assert st.ionization_runs == n_nodes
        assert st.brightness_runs == n_nodes

    # Both CPU and GPU must satisfy the #670 strict 0.1 mK minimize-memory criterion (rtol=0)
    np.testing.assert_allclose(
        cpu_off.global_quantities["brightness_temp"],
        cpu_on.global_quantities["brightness_temp"],
        rtol=0.0,
        atol=0.1,
    )
    np.testing.assert_allclose(
        gpu_off.global_quantities["brightness_temp"],
        gpu_on.global_quantities["brightness_temp"],
        rtol=0.0,
        atol=0.1,
    )
    # And GPU must match CPU within 0.1 mK at every redshift node (rtol=0)
    np.testing.assert_allclose(
        gpu_off.global_quantities["brightness_temp"],
        cpu_off.global_quantities["brightness_temp"],
        rtol=0.0,
        atol=0.1,
    )
    np.testing.assert_allclose(
        gpu_on.global_quantities["brightness_temp"],
        cpu_on.global_quantities["brightness_temp"],
        rtol=0.0,
        atol=0.1,
    )


@requires_cuda_runtime
@pytest.mark.filterwarnings(
    "ignore:^Your model .*uses the EPS conditional mass function:UserWarning"
)
@pytest.mark.parametrize("source_model", ["E-INTEGRAL", "CONST-ION-EFF"])
def test_pr670_3d_global_quantities_and_extrema(
    tmp_path: Path, source_model: str
) -> None:
    """3D GPU-dispatched equivalents of test_global_quantities[E-INTEGRAL & CONST-ION-EFF]."""
    inputs = _make_3d_evolution_inputs(source_model=source_model, seed=1234)
    lc_spec = p21.RectilinearLightconer.between_redshifts(
        min_redshift=6.0,
        max_redshift=25.0,
        quantities=("brightness_temp", "neutral_fraction", "spin_temperature"),
        resolution=inputs.simulation_options.cell_size,
    )

    with p21.config.use(USE_CUDA=False, direc=str(tmp_path / "cpu")):
        cpu_ic = p21.compute_initial_conditions(
            inputs=inputs, regenerate=True, write=False
        )
        cpu_lc = p21.run_lightcone(
            inputs=inputs,
            initial_conditions=cpu_ic,
            lightconer=lc_spec,
            regenerate=True,
            write=False,
        )

    lib.p21_cuda_reset_stats()
    with p21.config.use(USE_CUDA=True, direc=str(tmp_path / "gpu")):
        gpu_ic = p21.compute_initial_conditions(
            inputs=inputs, regenerate=True, write=False
        )
        gpu_lc = p21.run_lightcone(
            inputs=inputs,
            initial_conditions=gpu_ic,
            lightconer=lc_spec,
            regenerate=True,
            write=False,
        )
    st = _get_stats()
    n_nodes = len(inputs.node_redshifts)
    assert st.ic_runs == 1
    assert st.perturb_runs == n_nodes
    assert st.emissivity_runs == n_nodes
    assert st.radiation_update_runs > 0
    assert st.spin_temp_runs == n_nodes
    assert st.ionization_runs == n_nodes
    assert st.brightness_runs == n_nodes

    # Low-resolution density correlation (PR #670 saw ~0.988; native CUDA should be >0.999999)
    lo_cpu = cpu_ic.lowres_density.ravel().astype(np.float64)
    lo_gpu = gpu_ic.lowres_density.ravel().astype(np.float64)
    corr = float(np.corrcoef(lo_cpu, lo_gpu)[0, 1])
    assert corr > 0.999999, f"{source_model} lowres_density corr={corr}"

    # Global T21 extrema count & locations must match CPU (PR #670 had extra extremum)
    cpu_t21 = np.asarray(cpu_lc.global_quantities["brightness_temp"], dtype=np.float64)
    gpu_t21 = np.asarray(gpu_lc.global_quantities["brightness_temp"], dtype=np.float64)
    c_max, c_min = _local_extrema_indices(cpu_t21)
    g_max, g_min = _local_extrema_indices(gpu_t21)
    assert np.array_equal(g_max, c_max), (
        f"{source_model} maxima mismatch: {g_max} vs {c_max}"
    )
    assert np.array_equal(g_min, c_min), (
        f"{source_model} minima mismatch: {g_min} vs {c_min}"
    )
    np.testing.assert_allclose(gpu_t21, cpu_t21, rtol=0.0, atol=0.1)

    # Global xHI and Ts
    np.testing.assert_allclose(
        gpu_lc.global_quantities["neutral_fraction"],
        cpu_lc.global_quantities["neutral_fraction"],
        atol=1e-3,
        rtol=2e-3,
    )
    np.testing.assert_allclose(
        gpu_lc.global_quantities["spin_temperature"],
        cpu_lc.global_quantities["spin_temperature"],
        atol=0.1,
        rtol=2e-3,
    )

    # Brightness temperature voxel relative RMS & 21-cm power spectrum
    c_vox = cpu_lc.lightcones["brightness_temp"].astype(np.float64)
    g_vox = gpu_lc.lightcones["brightness_temp"].astype(np.float64)
    rel_rms = float(np.sqrt(np.mean((g_vox - c_vox) ** 2)) / np.sqrt(np.mean(c_vox**2)))
    assert rel_rms < 5e-3, f"{source_model} voxel rel_rms={rel_rms}"

    ps_c = get_power(
        c_vox, boxlength=cpu_lc.lightcone_dimensions, bins_upto_boxlen=True
    )
    ps_g = get_power(
        g_vox, boxlength=gpu_lc.lightcone_dimensions, bins_upto_boxlen=True
    )
    assert ps_c.power.shape == ps_g.power.shape
    valid = (
        np.isfinite(ps_c.power)
        & np.isfinite(ps_g.power)
        & np.isfinite(ps_c.bin_avg)
        & np.isfinite(ps_g.bin_avg)
    )
    assert int(np.sum(valid)) > 0, "Expected >=1 finite aligned power-spectrum k-bin"
    np.testing.assert_allclose(
        ps_g.bin_avg[valid], ps_c.bin_avg[valid], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        ps_g.power[valid], ps_c.power[valid], rtol=5e-3, atol=1e-3
    )
