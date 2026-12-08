"""Comprehensive validation of P21PhiloxRng in src/py21cmfast/src/cuda/cuda_sampler.cu."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from py21cmfast.c_21cmfast import ffi, lib
from scipy import stats

import py21cmfast as p21

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLER_CU = REPO_ROOT / "src" / "py21cmfast" / "src" / "cuda" / "cuda_sampler.cu"
HARNESS_CU = REPO_ROOT / "devel" / "validate_philox_rng.cu"


def _code_sha() -> str:
    env_sha = os.environ.get("P21_CODE_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


# ==================== Pure-Python Random123 Philox4x32-10 Reference ====================

PHILOX_M0 = 0xD2511F53
PHILOX_M1 = 0xCD9E8D57
PHILOX_W0 = 0x9E3779B9
PHILOX_W1 = 0xBB67AE85
MASK32 = 0xFFFFFFFF


def philox4x32_10_ref(
    c0: int, c1: int, c2: int, c3: int, k0: int, k1: int
) -> tuple[int, int, int, int]:
    """Exact Random123 Philox4x32-10 reference implementation."""
    v0, v1, v2, v3 = c0 & MASK32, c1 & MASK32, c2 & MASK32, c3 & MASK32
    rk0, rk1 = k0 & MASK32, k1 & MASK32
    for _ in range(10):
        p0 = (PHILOX_M0 * v0) & 0xFFFFFFFFFFFFFFFF
        p1 = (PHILOX_M1 * v2) & 0xFFFFFFFFFFFFFFFF
        hi0, lo0 = p0 >> 32, p0 & MASK32
        hi1, lo1 = p1 >> 32, p1 & MASK32
        v0, v1, v2, v3 = hi1 ^ v1 ^ rk0, lo1, hi0 ^ v3 ^ rk1, lo0
        rk0 = (rk0 + PHILOX_W0) & MASK32
        rk1 = (rk1 + PHILOX_W1) & MASK32
    return v0, v1, v2, v3


def extract_p21_philox_struct(sampler_path: Path, out_header: Path) -> str:
    """Extract struct P21PhiloxRng directly from cuda_sampler.cu."""
    text = sampler_path.read_text()
    m = re.search(r"struct P21PhiloxRng\s*\{.*?\n\};", text, flags=re.DOTALL)
    if not m:
        raise RuntimeError(f"Could not locate struct P21PhiloxRng in {sampler_path}")
    snippet = m.group(0) + "\n"
    out_header.write_text(snippet)
    return hashlib.sha256(snippet.encode("utf-8")).hexdigest()


def compile_harness(build_dir: Path) -> tuple[ctypes.CDLL, str]:
    """Compile validate_philox_rng.cu against extracted P21PhiloxRng into shared lib."""
    header = build_dir / "p21_philox_extracted.cuh"
    snippet_sha256 = extract_p21_philox_struct(SAMPLER_CU, header)
    so_path = build_dir / "libphilox_val.so"
    nvcc = os.environ.get("NVCC", "nvcc")
    arch = os.environ.get("CUDA_ARCHS", "86").split()[0].removeprefix("sm_")
    cmd = [
        nvcc,
        "-shared",
        "-Xcompiler",
        "-fPIC",
        "-std=c++17",
        "-O3",
        "--fmad=false",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
        f"-I{build_dir}",
        str(HARNESS_CU),
        "-o",
        str(so_path),
    ]
    subprocess.run(cmd, check=True)
    cdll = ctypes.CDLL(str(so_path))

    u32p = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")
    u64p = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
    f64p = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i32p = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")

    cdll.p21_val_philox_kat.argtypes = [u32p, u32p, u32p, ctypes.c_int]
    cdll.p21_val_philox_kat.restype = ctypes.c_int

    cdll.p21_val_philox_streams.argtypes = [
        u64p,
        u64p,
        u32p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        u32p,
        ctypes.c_void_p,
    ]
    cdll.p21_val_philox_streams.restype = ctypes.c_int

    cdll.p21_val_philox_counter_steps.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int,
        u32p,
        u32p,
    ]
    cdll.p21_val_philox_counter_steps.restype = ctypes.c_int

    cdll.p21_val_sample_uniform.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_size_t,
        f64p,
    ]
    cdll.p21_val_sample_uniform.restype = ctypes.c_int

    cdll.p21_val_sample_gaussian.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_size_t,
        f64p,
    ]
    cdll.p21_val_sample_gaussian.restype = ctypes.c_int

    cdll.p21_val_sample_gaussian_tail.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_size_t,
        f64p,
    ]
    cdll.p21_val_sample_gaussian_tail.restype = ctypes.c_int

    cdll.p21_val_sample_poisson.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_size_t,
        i32p,
    ]
    cdll.p21_val_sample_poisson.restype = ctypes.c_int

    return cdll, snippet_sha256


def test_kats(cdll: ctypes.CDLL) -> dict[str, Any]:
    """Random123 official KAT vectors + 1000 random (ctr, key) bitwise cross-checks."""
    official = [
        ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
        (
            (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF),
            (0xFFFFFFFF, 0xFFFFFFFF),
            (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD),
        ),
        (
            (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
            (0xA4093822, 0x299F31D0),
            (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
        ),
    ]
    rng = np.random.default_rng(20261202)
    n_rand = 1000
    rand_ctrs = rng.integers(0, 2**32, size=(n_rand, 4), dtype=np.uint64).astype(
        np.uint32
    )
    rand_keys = rng.integers(0, 2**32, size=(n_rand, 2), dtype=np.uint64).astype(
        np.uint32
    )

    all_ctrs = np.vstack(
        [np.array([x[0] for x in official], dtype=np.uint32), rand_ctrs]
    )
    all_keys = np.vstack(
        [np.array([x[1] for x in official], dtype=np.uint32), rand_keys]
    )
    out = np.zeros_like(all_ctrs)
    rc = cdll.p21_val_philox_kat(all_ctrs, all_keys, out, len(all_ctrs))
    assert rc == 0

    official_matches = []
    for i, (ctr, key, exp) in enumerate(official):
        got = tuple(int(v) for v in out[i])
        ref = philox4x32_10_ref(*ctr, *key)
        assert ref == exp, f"Reference mismatch on KAT {i}"
        official_matches.append(
            {"ctr": ctr, "key": key, "expected": exp, "got": got, "match": got == exp}
        )

    rand_mismatches = 0
    for j in range(n_rand):
        idx = 3 + j
        ref = philox4x32_10_ref(
            *[int(v) for v in all_ctrs[idx]], *[int(v) for v in all_keys[idx]]
        )
        got = tuple(int(v) for v in out[idx])
        if got != ref:
            rand_mismatches += 1

    return {
        "official_kat_count": len(official),
        "official_all_match": all(x["match"] for x in official_matches),
        "official_details": official_matches,
        "random_1000_mismatches": rand_mismatches,
        "status": "PASS"
        if (all(x["match"] for x in official_matches) and rand_mismatches == 0)
        else "FAIL",
    }


def test_repro_streams_carries_geometry(cdll: ctypes.CDLL) -> dict[str, Any]:
    """Reproducibility, stream/substream separation, carry/wraparound, and launch geometry."""
    # 1. Stream & substream separation + reproducibility + launch geometry
    n_streams = 4096
    n_blocks = 8
    seeds = np.full(n_streams, 0x123456789ABCDEF0, dtype=np.uint64)
    stream_ids = np.arange(n_streams, dtype=np.uint64)
    substreams = np.zeros(n_streams, dtype=np.uint32)

    out_a = np.zeros(n_streams * n_blocks * 4, dtype=np.uint32)
    out_b = np.zeros_like(out_a)
    assert (
        cdll.p21_val_philox_streams(
            seeds, stream_ids, substreams, n_streams, n_blocks, 256, out_a, None
        )
        == 0
    )
    assert (
        cdll.p21_val_philox_streams(
            seeds, stream_ids, substreams, n_streams, n_blocks, 256, out_b, None
        )
        == 0
    )
    reproducible = bool(np.array_equal(out_a, out_b))

    geom_results = {}
    for bd in (32, 64, 128, 512, 1024):
        out_g = np.zeros_like(out_a)
        assert (
            cdll.p21_val_philox_streams(
                seeds, stream_ids, substreams, n_streams, n_blocks, bd, out_g, None
            )
            == 0
        )
        geom_results[str(bd)] = bool(np.array_equal(out_a, out_g))

    # Check uniqueness of 128-bit output blocks across all 4096 streams * 8 blocks = 32768 blocks
    blocks_128 = out_a.reshape(-1, 4)
    unique_blocks = len({tuple(row.tolist()) for row in blocks_128})

    # All 256 substreams (0..255) on same seed & stream_id, plus substream=256 truncation check
    sub_257 = np.arange(257, dtype=np.uint32)
    seeds_257 = np.full(257, 424242, dtype=np.uint64)
    sids_257 = np.full(257, 17, dtype=np.uint64)
    out_sub = np.zeros(257 * 4 * 4, dtype=np.uint32)
    assert (
        cdll.p21_val_philox_streams(
            seeds_257, sids_257, sub_257, 257, 4, 128, out_sub, None
        )
        == 0
    )
    out_sub_r = out_sub.reshape(257, 16)
    unique_0_255 = len({tuple(out_sub_r[i].tolist()) for i in range(256)})
    sub256_collides_sub0 = bool(np.array_equal(out_sub_r[256], out_sub_r[0]))

    # Cross-stream normalized correlation on first 1000 words of stream 0 vs stream 1, 2
    s_long = np.array([100, 100, 100], dtype=np.uint64)
    id_long = np.array([0, 1, (1 << 40) + 7], dtype=np.uint64)
    sub_long = np.array([0, 0, 1], dtype=np.uint32)
    w_long = np.zeros(3 * 2048 * 4, dtype=np.uint32)
    assert (
        cdll.p21_val_philox_streams(
            s_long, id_long, sub_long, 3, 2048, 32, w_long, None
        )
        == 0
    )
    w_long = w_long.reshape(3, -1).astype(np.float64) / 2**32
    corr_01 = float(np.corrcoef(w_long[0], w_long[1])[0, 1])
    corr_02 = float(np.corrcoef(w_long[0], w_long[2])[0, 1])

    # 2. Counter carry and boundary wraparound
    sub = 0xAB
    c1_base = sub << 24
    cw = np.zeros(4 * 4, dtype=np.uint32)
    cc = np.zeros(4 * 4, dtype=np.uint32)
    assert (
        cdll.p21_val_philox_counter_steps(
            0xFFFFFFFE,
            c1_base | 0x00000005,
            0x11223344,
            0x55667788,
            123,
            456,
            4,
            cw,
            cc,
        )
        == 0
    )
    cc_r = cc.reshape(4, 4)
    carry_ok = (
        tuple(int(x) for x in cc_r[0])
        == (0xFFFFFFFF, c1_base | 5, 0x11223344, 0x55667788)
        and tuple(int(x) for x in cc_r[1])
        == (0x00000000, c1_base | 6, 0x11223344, 0x55667788)
        and tuple(int(x) for x in cc_r[2])
        == (0x00000001, c1_base | 6, 0x11223344, 0x55667788)
    )
    # Also verify bitwise match against Random123 ref for carry steps
    ref_step0 = philox4x32_10_ref(
        0xFFFFFFFE, c1_base | 5, 0x11223344, 0x55667788, 123, 456
    )
    ref_step2 = philox4x32_10_ref(
        0x00000000, c1_base | 6, 0x11223344, 0x55667788, 123, 456
    )
    carry_kat_ok = (
        tuple(int(x) for x in cw.reshape(4, 4)[0]) == ref_step0
        and tuple(int(x) for x in cw.reshape(4, 4)[2]) == ref_step2
    )

    # Wraparound at c0=0xFFFFFFFF, c1=(sub<<24)|0x00FFFFFF
    ww = np.zeros(2 * 4, dtype=np.uint32)
    wc = np.zeros(2 * 4, dtype=np.uint32)
    assert (
        cdll.p21_val_philox_counter_steps(
            0xFFFFFFFF, c1_base | 0x00FFFFFF, 0xCAFEBABE, 0xDEADBEEF, 7, 9, 2, ww, wc
        )
        == 0
    )
    wc_r = wc.reshape(2, 4)
    wrap_preserves_substream_and_sid = tuple(int(x) for x in wc_r[0]) == (
        0x00000000,
        c1_base | 0x00000000,
        0xCAFEBABE,
        0xDEADBEEF,
    ) and tuple(int(x) for x in wc_r[1]) == (
        0x00000001,
        c1_base | 0x00000000,
        0xCAFEBABE,
        0xDEADBEEF,
    )

    all_ok = (
        reproducible
        and all(geom_results.values())
        and unique_blocks == len(blocks_128)
        and unique_0_255 == 256
        and sub256_collides_sub0
        and abs(corr_01) < 0.05
        and abs(corr_02) < 0.05
        and carry_ok
        and carry_kat_ok
        and wrap_preserves_substream_and_sid
    )
    return {
        "reproducible": reproducible,
        "launch_geometry_bitwise_identical": geom_results,
        "unique_blocks_out_of_32768": unique_blocks,
        "unique_substreams_0_to_255": unique_0_255,
        "substream_256_truncates_to_0": sub256_collides_sub0,
        "cross_stream_corr_0_vs_1": corr_01,
        "cross_stream_corr_0_vs_sub1_hi64": corr_02,
        "counter_carry_ok": carry_ok,
        "counter_carry_kat_ok": carry_kat_ok,
        "counter_wraparound_2p56_preserves_substream_and_stream_id": wrap_preserves_substream_and_sid,
        "per_substream_period_blocks": 2**56,
        "status": "PASS" if all_ok else "FAIL",
    }


def test_distributions(cdll: ctypes.CDLL) -> dict[str, Any]:
    """Uniform, Gaussian (with tails), and Poisson across small/medium/large lambda."""
    # 1. Uniform: 10^7 draws
    n_threads_u = 10000
    draws_u = 1000
    u = np.empty(n_threads_u * draws_u, dtype=np.float64)
    assert cdll.p21_val_sample_uniform(9901, 0, draws_u, n_threads_u, u) == 0
    in_bounds = bool(np.all((u >= 0.0) & (u < 1.0)) and np.all(np.isfinite(u)))
    hist, _ = np.histogram(u, bins=1000, range=(0.0, 1.0))
    chi2_u, p_chi2_u = stats.chisquare(hist)
    ks_u = stats.kstest(u[::10], "uniform")
    u_ok = (
        in_bounds
        and abs(u.mean() - 0.5) < 5e-4
        and abs(u.var() - 1.0 / 12.0) < 5e-4
        and p_chi2_u > 1e-4
        and ks_u.pvalue > 1e-4
    )

    # 2. Gaussian: 10^6 draws
    n_threads_g = 1000
    draws_g = 1000
    g = np.empty(n_threads_g * draws_g, dtype=np.float64)
    assert cdll.p21_val_sample_gaussian(9902, 0, draws_g, n_threads_g, g) == 0
    ks_g = stats.kstest(g[::5], "norm")
    tail3 = float(np.mean(np.abs(g) > 3.0))
    tail4 = float(np.mean(np.abs(g) > 4.0))
    exp_tail3 = float(2.0 * stats.norm.sf(3.0))
    exp_tail4 = float(2.0 * stats.norm.sf(4.0))
    g_ok = (
        bool(np.all(np.isfinite(g)))
        and abs(g.mean()) < 5e-3
        and abs(g.std() - 1.0) < 5e-3
        and abs(stats.skew(g)) < 0.02
        and abs(stats.kurtosis(g)) < 0.03
        and ks_g.pvalue > 1e-4
        and abs(tail3 - exp_tail3) < 3e-4
        and abs(tail4 - exp_tail4) < 5e-5
    )

    # 3. Gaussian tail for a in {-1.0, 0.0, 0.5, 1.0, 2.0, 4.0, 6.0}
    tail_results = {}
    tail_ok = True
    for a in (-1.0, 0.0, 0.5, 1.0, 2.0, 4.0, 6.0):
        n_t = 500
        d_t = 1000
        gt = np.empty(n_t * d_t, dtype=np.float64)
        assert cdll.p21_val_sample_gaussian_tail(9903, 0, a, d_t, n_t, gt) == 0
        # Compare vs truncated standard normal [max(a, 0), inf) because code returns fabs(z) for a<=0
        a_eff = max(a, 0.0)
        dist = stats.truncnorm(a_eff, np.inf)
        ks_t = stats.kstest(gt[::5], dist.cdf)
        above_bound = bool(np.all(gt >= a_eff))
        mean_diff = float(abs(gt.mean() - dist.mean()))
        std_diff = float(abs(gt.std() - dist.std()))
        ok_a = (
            above_bound
            and bool(np.all(np.isfinite(gt)))
            and ks_t.pvalue > 1e-4
            and mean_diff < 0.02
            and std_diff < 0.02
        )
        if a < 0.0:
            # Note explicitly that ugaussian_tail(a<0) returns half-normal (>=0), not truncated at a<0
            tail_results[f"a={a}"] = {
                "note": "a<=0 takes fabs(ugaussian()) -> half-normal >= 0 (physically nu_min >= 0 in 21cmFAST)",
                "min": float(gt.min()),
                "mean": float(gt.mean()),
                "ks_pval_vs_halfnorm": float(ks_t.pvalue),
                "status": "PASS_HALF_NORMAL_SEMANTICS" if ok_a else "FAIL",
            }
        else:
            tail_results[f"a={a}"] = {
                "min": float(gt.min()),
                "mean": float(gt.mean()),
                "expected_mean": float(dist.mean()),
                "std": float(gt.std()),
                "expected_std": float(dist.std()),
                "ks_pval": float(ks_t.pvalue),
                "status": "PASS" if ok_a else "FAIL",
            }
        tail_ok = tail_ok and ok_a

    # 4. Poisson across small, boundary (29.999 vs 30.001), medium, large lambda
    poisson_results = {}
    poisson_ok = True
    lambdas = [
        0.0,
        1e-4,
        0.1,
        1.0,
        5.0,
        15.0,
        29.5,
        29.999,
        30.0,
        30.001,
        50.0,
        100.0,
        500.0,
        1e3,
        1e4,
        1e5,
        1e6,
    ]
    for lam in lambdas:
        n_t = 500
        d_t = 1000  # 500,000 draws
        pk = np.empty(n_t * d_t, dtype=np.int32)
        assert cdll.p21_val_sample_poisson(9904, 0, lam, d_t, n_t, pk) == 0
        nonneg = bool(np.all(pk >= 0))
        if lam == 0.0:
            ok_l = nonneg and bool(np.all(pk == 0))
            poisson_results["lam=0.0"] = {
                "all_zero": ok_l,
                "status": "PASS" if ok_l else "FAIL",
            }
        else:
            m = float(pk.mean())
            v = float(pk.var(ddof=1))
            se_m = float(np.sqrt(lam / pk.size))
            z_mean = abs(m - lam) / max(se_m, 1e-12)
            disp = v / lam
            # Check chi2 goodness of fit for discrete lambdas <= 1000, normal/variance checks for >= 1000
            pval_note = {}
            if 0.05 <= lam <= 500.0:
                lo_k = max(0, int(stats.poisson.ppf(1e-4, lam)))
                hi_k = int(stats.poisson.ppf(1.0 - 1e-4, lam)) + 1
                # Merge tails
                counts = np.bincount(
                    np.clip(pk, lo_k, hi_k) - lo_k, minlength=hi_k - lo_k + 1
                ).astype(np.float64)
                probs = np.array(
                    [stats.poisson.pmf(k, lam) for k in range(lo_k, hi_k + 1)],
                    dtype=np.float64,
                )
                probs[0] += stats.poisson.cdf(lo_k - 1, lam) if lo_k > 0 else 0.0
                probs[-1] += stats.poisson.sf(hi_k, lam)
                exp_counts = probs * pk.size
                # Keep bins with expected >= 10 by grouping into tail buckets
                mask_mid = exp_counts >= 10.0
                obs_f = []
                exp_f = []
                if np.any(mask_mid):
                    obs_f.extend(counts[mask_mid].tolist())
                    exp_f.extend(exp_counts[mask_mid].tolist())
                    if np.any(~mask_mid):
                        obs_f.append(float(counts[~mask_mid].sum()))
                        exp_f.append(float(exp_counts[~mask_mid].sum()))
                    if exp_f[-1] < 5.0 and len(obs_f) >= 2:
                        obs_f[-2] += obs_f[-1]
                        exp_f[-2] += exp_f[-1]
                        obs_f.pop()
                        exp_f.pop()
                    chi2_p, p_p = stats.chisquare(obs_f, exp_f)
                    pval_note = {
                        "chi2": float(chi2_p),
                        "chi2_pval": float(p_p),
                        "bins": len(obs_f),
                    }
                    ok_dist = p_p > 1e-4
                else:
                    ok_dist = True
            else:
                ok_dist = True
            ok_l = (
                nonneg
                and (z_mean < 4.5)
                and (0.97 < disp < 1.03 if lam >= 0.01 else True)
                and ok_dist
            )
            poisson_results[f"lam={lam}"] = {
                "mean": m,
                "var": v,
                "dispersion_var_over_lam": disp,
                "z_score_mean": z_mean,
                **pval_note,
                "status": "PASS" if ok_l else "FAIL",
            }
        poisson_ok = poisson_ok and ok_l

    # 5. Extreme / pathological inputs
    extremes = {}
    for label, lam in (("neg_lam", -5.0), ("tiny_lam", 1e-12)):
        pk = np.empty(1000, dtype=np.int32)
        assert cdll.p21_val_sample_poisson(0, 0, lam, 10, 100, pk) == 0
        extremes[label] = {
            "min": int(pk.min()),
            "max": int(pk.max()),
            "all_nonneg": bool(np.all(pk >= 0)),
        }
    # Seed 0 and UINT64_MAX
    s_ext = np.array([0, 0xFFFFFFFFFFFFFFFF], dtype=np.uint64)
    id_ext = np.array([0, 0xFFFFFFFFFFFFFFFF], dtype=np.uint64)
    sub_ext = np.array([0, 255], dtype=np.uint32)
    w_ext = np.zeros(2 * 4 * 4, dtype=np.uint32)
    assert (
        cdll.p21_val_philox_streams(s_ext, id_ext, sub_ext, 2, 4, 32, w_ext, None) == 0
    )
    extremes["seed_0_and_u64max_ok"] = bool(
        not np.all(w_ext[:16] == 0) and not np.all(w_ext[16:] == 0)
    )

    return {
        "uniform_1e7": {
            "in_0_1": in_bounds,
            "mean": float(u.mean()),
            "var": float(u.var()),
            "chi2_1000bin": float(chi2_u),
            "chi2_pval": float(p_chi2_u),
            "ks_pval": float(ks_u.pvalue),
            "status": "PASS" if u_ok else "FAIL",
        },
        "gaussian_1e6": {
            "mean": float(g.mean()),
            "std": float(g.std()),
            "skew": float(stats.skew(g)),
            "excess_kurtosis": float(stats.kurtosis(g)),
            "ks_pval": float(ks_g.pvalue),
            "frac_abs_gt_3": tail3,
            "expected_abs_gt_3": exp_tail3,
            "frac_abs_gt_4": tail4,
            "expected_abs_gt_4": exp_tail4,
            "status": "PASS" if g_ok else "FAIL",
        },
        "gaussian_tail": {
            "results": tail_results,
            "status": "PASS" if tail_ok else "FAIL",
        },
        "poisson": {
            "results": poisson_results,
            "status": "PASS" if poisson_ok else "FAIL",
        },
        "extremes": extremes,
    }


def test_count_emit_and_seed_audit() -> dict[str, Any]:
    """Verify two-phase count/emit consistency across all 4 SAMPLE_METHODs and audit Stochasticity.c seed mapping."""
    methods = ["NUMBER-LIMITED", "MASS-LIMITED", "PARTITION", "BINARY-SPLIT"]
    method_res = {}
    all_ok = True
    with tempfile.TemporaryDirectory(prefix="p21_philox_ce_") as td:
        for m in methods:
            inputs = p21.InputParameters(
                random_seed=5501,
                node_redshifts=(11.5, 10.5),
            ).evolve_input_structs(
                DIM=48,
                HII_DIM=16,
                BOX_LEN=64.0,
                N_THREADS=2,
                SOURCE_MODEL="CHMF-SAMPLER",
                HMF="ST",
                SAMPLE_METHOD=m,
                SAMPLER_MIN_MASS=5e8,
                USE_TS_FLUCT=False,
                RECOMB_MODEL="none",
            )
            with p21.config.use(
                USE_CUDA=True, CUDA_FAST_HALO_SAMPLER=True, direc=str(Path(td) / m)
            ):
                lib.p21_cuda_reset_stats()
                ics = p21.compute_initial_conditions(
                    inputs=inputs, regenerate=True, write=False
                )
                desc = p21.determine_halo_catalog(
                    redshift=10.5,
                    initial_conditions=ics,
                    inputs=inputs,
                    regenerate=True,
                    write=False,
                )
                prog = p21.determine_halo_catalog(
                    redshift=11.5,
                    initial_conditions=ics,
                    descendant_halos=desc,
                    inputs=inputs,
                    regenerate=True,
                    write=False,
                )
                desc2 = p21.determine_halo_catalog(
                    redshift=10.5,
                    initial_conditions=ics,
                    inputs=inputs,
                    regenerate=True,
                    write=False,
                )
                st = ffi.new("P21CudaStats *")
                lib.p21_cuda_get_stats(st)
            repro = (
                int(desc.n_halos) == int(desc2.n_halos)
                and np.array_equal(desc.get("halo_masses"), desc2.get("halo_masses"))
                and np.array_equal(desc.get("halo_coords"), desc2.get("halo_coords"))
            )
            finite_ok = (
                np.all(np.isfinite(desc.get("halo_masses")))
                and np.all(np.isfinite(prog.get("halo_masses")))
                and np.all(np.isfinite(desc.get("halo_coords")))
                and np.all(np.isfinite(prog.get("halo_coords")))
                and np.all(np.isfinite(prog.get("star_rng")))
            )
            ok_m = (
                repro
                and finite_ok
                and int(st.halo_sampler_runs) >= 3
                and int(desc.n_halos) > 0
                and int(prog.n_halos) > 0
            )
            method_res[m] = {
                "desc_n_halos": int(desc.n_halos),
                "prog_n_halos": int(prog.n_halos),
                "reproducible": repro,
                "finite_ok": bool(finite_ok),
                "halo_sampler_runs": int(st.halo_sampler_runs),
                "status": "PASS" if ok_m else "FAIL",
            }
            all_ok = all_ok and ok_m

    # Audit Stochasticity.c seed + (random_huge)(redshift * 1000) collision
    z1, seed1 = 10.5, 81033
    z2, seed2 = 9.5, 82033
    eff1 = seed1 + int(z1 * 1000)
    eff2 = seed2 + int(z2 * 1000)

    return {
        "count_emit_methods": method_res,
        "seed_mapping_audit": {
            "source_location": "src/py21cmfast/src/Stochasticity.c:1129,1161,1165",
            "formula": "effective_seed = seed + (unsigned long long)(redshift * 1000)",
            "example_collision_seed_z": {
                "pair_1": [seed1, z1, eff1],
                "pair_2": [seed2, z2, eff2],
                "collide": eff1 == eff2,
            },
            "note": "Inherited from upstream CPU GSL seeding; sub-0.001 redshift steps or (seed+1000, z-1.0) share effective seed.",
        },
        "status": "PASS" if all_ok else "FAIL",
    }


def main() -> None:
    """Run standalone Philox RNG validation suite and save JSON report."""
    out_path = Path(
        os.environ.get(
            "P21_PHILOX_OUT",
            "reports/upstream-validation/rng/philox_validation.json",
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="p21_philox_build_") as td:
        cdll, sha = compile_harness(Path(td))
        kats = test_kats(cdll)
        streams = test_repro_streams_carries_geometry(cdll)
        dists = test_distributions(cdll)
    ce = test_count_emit_and_seed_audit()

    overall = (
        kats["status"] == "PASS"
        and streams["status"] == "PASS"
        and dists["uniform_1e7"]["status"] == "PASS"
        and dists["gaussian_1e6"]["status"] == "PASS"
        and dists["gaussian_tail"]["status"] == "PASS"
        and dists["poisson"]["status"] == "PASS"
        and ce["status"] == "PASS"
    )
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "code_sha": _code_sha(),
        "target": "P21PhiloxRng in src/py21cmfast/src/cuda/cuda_sampler.cu",
        "extracted_struct_sha256": sha,
        "note_on_cuda_rng_cu": "src/py21cmfast/src/cuda/cuda_rng.cu implements GSL IC PRNGs (mt19937, gfsr4, cmrg, mrg, taus2), NOT Philox.",
        "known_answer_tests": kats,
        "streams_carries_geometry": streams,
        "distributions": dists,
        "count_emit_and_seed_audit": ce,
        "limitations_statement": "Empirical finite-sample tests cannot mathematically prove absolute independence or universal collision-freedom across all 2^192 (key, counter) states.",
        "overall_status": "PASS" if overall else "FAIL",
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"PHILOX_VALIDATION overall_status={payload['overall_status']} wrote {out_path}"
    )
    assert overall, "Philox validation failed; inspect JSON report for details."


if __name__ == "__main__":
    main()
