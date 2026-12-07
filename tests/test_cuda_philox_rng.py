"""Pytest suite for Phase 2 Philox4x32-10 RNG validation and smoke checks."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from py21cmfast.c_21cmfast import ffi, lib
from scipy import stats

import py21cmfast as p21

requires_cuda_runtime = pytest.mark.skipif(
    lib.p21_cuda_is_compiled() == 0 or lib.p21_cuda_is_available() == 0,
    reason="Native CUDA runtime is not compiled or no CUDA device is available.",
)


@requires_cuda_runtime
def test_p21_philox_kat_streams_carries_and_geometry() -> None:
    """Validate production P21PhiloxRng against Random123 KATs, carries, wraparound, and launch geometry."""
    from devel.run_philox_validation import (
        compile_harness,
        test_kats,
        test_repro_streams_carries_geometry,
    )

    with tempfile.TemporaryDirectory(prefix="p21_philox_pytest_") as td:
        cdll, _ = compile_harness(Path(td))
        kats = test_kats(cdll)
        assert kats["status"] == "PASS", kats
        streams = test_repro_streams_carries_geometry(cdll)
        assert streams["status"] == "PASS", streams


@requires_cuda_runtime
def test_p21_philox_distribution_smoke() -> None:
    """Low-cost distribution smoke tests (Uniform, Gaussian, tail, Poisson) via production P21PhiloxRng."""
    from devel.run_philox_validation import compile_harness

    with tempfile.TemporaryDirectory(prefix="p21_philox_dist_smoke_") as td:
        cdll, _ = compile_harness(Path(td))

        # 1. Uniform in [0, 1): 50,000 draws
        u = np.empty(50_000, dtype=np.float64)
        assert cdll.p21_val_sample_uniform(7101, 0, 100, 500, u) == 0
        assert np.all(np.isfinite(u))
        assert np.all((u >= 0.0) & (u < 1.0))
        assert abs(float(u.mean()) - 0.5) < 0.01
        assert stats.kstest(u, "uniform").pvalue > 1e-4

        # 2. Standard Gaussian: 50,000 draws
        g = np.empty(50_000, dtype=np.float64)
        assert cdll.p21_val_sample_gaussian(7102, 0, 100, 500, g) == 0
        assert np.all(np.isfinite(g))
        assert abs(float(g.mean())) < 0.02
        assert abs(float(g.std()) - 1.0) < 0.02
        assert stats.kstest(g, "norm").pvalue > 1e-4

        # 3. Gaussian tail a=2.0: 20,000 draws
        gt = np.empty(20_000, dtype=np.float64)
        assert cdll.p21_val_sample_gaussian_tail(7103, 0, 2.0, 100, 200, gt) == 0
        assert np.all(np.isfinite(gt))
        assert np.all(gt >= 2.0)
        assert stats.kstest(gt, stats.truncnorm(2.0, np.inf).cdf).pvalue > 1e-4

        # 4. Poisson across Knuth/PTRS boundary (lambda=30): 20,000 draws per lambda
        for lam in (0.0, 1.0, 29.999, 30.001, 100.0, 1e4):
            pk = np.empty(20_000, dtype=np.int32)
            assert cdll.p21_val_sample_poisson(7104, 0, float(lam), 100, 200, pk) == 0
            assert np.all(pk >= 0)
            if lam == 0.0:
                assert np.all(pk == 0)
            else:
                z_mean = abs(float(pk.mean()) - lam) / np.sqrt(lam / pk.size)
                disp = float(pk.var(ddof=1)) / lam
                assert z_mean < 4.5, f"Poisson mean z={z_mean} for lam={lam}"
                assert 0.90 < disp < 1.10, f"Poisson disp={disp} for lam={lam}"


@requires_cuda_runtime
def test_p21_philox_count_emit_smoke(tmp_path: Path) -> None:
    """Low-cost production CHMF count/emit determinism smoke test across all 4 SAMPLE_METHODs."""
    for method in ("NUMBER-LIMITED", "MASS-LIMITED", "PARTITION", "BINARY-SPLIT"):
        inputs = p21.InputParameters(
            random_seed=5601, node_redshifts=(11.5, 10.5)
        ).evolve_input_structs(
            DIM=32,
            HII_DIM=16,
            BOX_LEN=64.0,
            N_THREADS=2,
            SOURCE_MODEL="CHMF-SAMPLER",
            HMF="ST",
            SAMPLE_METHOD=method,
            SAMPLER_MIN_MASS=5e8,
            USE_TS_FLUCT=False,
            RECOMB_MODEL="none",
        )
        with p21.config.use(
            USE_CUDA=True, CUDA_FAST_HALO_SAMPLER=True, direc=str(tmp_path / method)
        ):
            lib.p21_cuda_reset_stats()
            ics = p21.compute_initial_conditions(
                inputs=inputs, regenerate=True, write=False
            )
            d1 = p21.determine_halo_catalog(
                redshift=10.5,
                initial_conditions=ics,
                inputs=inputs,
                regenerate=True,
                write=False,
            )
            prog = p21.determine_halo_catalog(
                redshift=11.5,
                initial_conditions=ics,
                descendant_halos=d1,
                inputs=inputs,
                regenerate=True,
                write=False,
            )
            d2 = p21.determine_halo_catalog(
                redshift=10.5,
                initial_conditions=ics,
                inputs=inputs,
                regenerate=True,
                write=False,
            )
            st = ffi.new("P21CudaStats *")
            lib.p21_cuda_get_stats(st)

        assert int(st.halo_sampler_runs) >= 3
        assert int(d1.n_halos) > 0
        assert int(prog.n_halos) > 0
        assert int(d1.n_halos) == int(d2.n_halos)
        assert np.array_equal(d1.get("halo_masses"), d2.get("halo_masses"))
        assert np.array_equal(d1.get("halo_coords"), d2.get("halo_coords"))
        assert np.all(np.isfinite(prog.get("halo_masses")))
        assert np.all(np.isfinite(prog.get("halo_coords")))
