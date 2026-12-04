#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Generated at build time directly from src/py21cmfast/src/cuda/cuda_sampler.cu */
#include "p21_philox_extracted.cuh"

__global__ void kat_raw_kernel(const uint32_t *ctrs4, const uint32_t *keys2, uint32_t *out4, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    P21PhiloxRng rng{};
    rng.c0 = ctrs4[4 * i + 0];
    rng.c1 = ctrs4[4 * i + 1];
    rng.c2 = ctrs4[4 * i + 2];
    rng.c3 = ctrs4[4 * i + 3];
    rng.k0 = keys2[2 * i + 0];
    rng.k1 = keys2[2 * i + 1];
    rng.idx = 4;
    rng.refill();
    out4[4 * i + 0] = rng.buf[0];
    out4[4 * i + 1] = rng.buf[1];
    out4[4 * i + 2] = rng.buf[2];
    out4[4 * i + 3] = rng.buf[3];
}

__global__ void init_and_gen_blocks_kernel(const uint64_t *seeds, const uint64_t *stream_ids,
                                           const uint32_t *substreams, int n_streams, int n_blocks,
                                           uint32_t *out_words, uint32_t *out_final_c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_streams) return;
    P21PhiloxRng rng{};
    rng.init(seeds[i], stream_ids[i], substreams[i]);
    for (int b = 0; b < n_blocks; ++b) {
        for (int w = 0; w < 4; ++w) {
            out_words[(size_t)(i * n_blocks + b) * 4 + w] = rng.next_u32();
        }
    }
    if (out_final_c) {
        out_final_c[4 * i + 0] = rng.c0;
        out_final_c[4 * i + 1] = rng.c1;
        out_final_c[4 * i + 2] = rng.c2;
        out_final_c[4 * i + 3] = rng.c3;
    }
}

__global__ void counter_step_kernel(uint32_t c0_init, uint32_t c1_init, uint32_t c2_init,
                                    uint32_t c3_init, uint32_t k0, uint32_t k1, int n_steps,
                                    uint32_t *out_words, uint32_t *out_ctrs) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    P21PhiloxRng rng{};
    rng.c0 = c0_init;
    rng.c1 = c1_init;
    rng.c2 = c2_init;
    rng.c3 = c3_init;
    rng.k0 = k0;
    rng.k1 = k1;
    rng.idx = 4;
    for (int s = 0; s < n_steps; ++s) {
        rng.refill();
        out_ctrs[4 * s + 0] = rng.c0;
        out_ctrs[4 * s + 1] = rng.c1;
        out_ctrs[4 * s + 2] = rng.c2;
        out_ctrs[4 * s + 3] = rng.c3;
        out_words[4 * s + 0] = rng.buf[0];
        out_words[4 * s + 1] = rng.buf[1];
        out_words[4 * s + 2] = rng.buf[2];
        out_words[4 * s + 3] = rng.buf[3];
    }
}

__global__ void sample_uniform_kernel(uint64_t seed, uint32_t substream, int draws_per_thread,
                                      size_t n_threads, double *out) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    P21PhiloxRng rng{};
    rng.init(seed, (uint64_t)tid, substream);
    for (int d = 0; d < draws_per_thread; ++d) {
        out[tid * (size_t)draws_per_thread + (size_t)d] = rng.uniform();
    }
}

__global__ void sample_gaussian_kernel(uint64_t seed, uint32_t substream, int draws_per_thread,
                                       size_t n_threads, double *out) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    P21PhiloxRng rng{};
    rng.init(seed, (uint64_t)tid, substream);
    for (int d = 0; d < draws_per_thread; ++d) {
        out[tid * (size_t)draws_per_thread + (size_t)d] = rng.ugaussian();
    }
}

__global__ void sample_gaussian_tail_kernel(uint64_t seed, uint32_t substream, double a,
                                            int draws_per_thread, size_t n_threads, double *out) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    P21PhiloxRng rng{};
    rng.init(seed, (uint64_t)tid, substream);
    for (int d = 0; d < draws_per_thread; ++d) {
        out[tid * (size_t)draws_per_thread + (size_t)d] = rng.ugaussian_tail(a);
    }
}

__global__ void sample_poisson_kernel(uint64_t seed, uint32_t substream, double lam,
                                      int draws_per_thread, size_t n_threads, int *out) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    P21PhiloxRng rng{};
    rng.init(seed, (uint64_t)tid, substream);
    for (int d = 0; d < draws_per_thread; ++d) {
        out[tid * (size_t)draws_per_thread + (size_t)d] = rng.poisson(lam);
    }
}

extern "C" {

int p21_val_philox_kat(const uint32_t *ctrs4, const uint32_t *keys2, uint32_t *out4, int n) {
    uint32_t *dc = nullptr, *dk = nullptr, *dout = nullptr;
    if (cudaMalloc(&dc, 4ULL * n * sizeof(uint32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&dk, 2ULL * n * sizeof(uint32_t)) != cudaSuccess) { cudaFree(dc); return -1; }
    if (cudaMalloc(&dout, 4ULL * n * sizeof(uint32_t)) != cudaSuccess) { cudaFree(dc); cudaFree(dk); return -1; }
    cudaMemcpy(dc, ctrs4, 4ULL * n * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dk, keys2, 2ULL * n * sizeof(uint32_t), cudaMemcpyHostToDevice);
    int blocks = (n + 255) / 256;
    kat_raw_kernel<<<blocks, 256>>>(dc, dk, dout, n);
    cudaError_t err = cudaDeviceSynchronize();
    cudaMemcpy(out4, dout, 4ULL * n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaFree(dc); cudaFree(dk); cudaFree(dout);
    return err == cudaSuccess ? 0 : -1;
}

int p21_val_philox_streams(const uint64_t *seeds, const uint64_t *stream_ids,
                           const uint32_t *substreams, int n_streams, int n_blocks, int block_dim,
                           uint32_t *out_words, uint32_t *out_final_c) {
    uint64_t *ds = nullptr, *did = nullptr;
    uint32_t *dsub = nullptr, *dw = nullptr, *dc = nullptr;
    if (cudaMalloc(&ds, (size_t)n_streams * sizeof(uint64_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&did, (size_t)n_streams * sizeof(uint64_t)) != cudaSuccess) { cudaFree(ds); return -1; }
    if (cudaMalloc(&dsub, (size_t)n_streams * sizeof(uint32_t)) != cudaSuccess) { cudaFree(ds); cudaFree(did); return -1; }
    size_t wbytes = (size_t)n_streams * (size_t)n_blocks * 4ULL * sizeof(uint32_t);
    if (cudaMalloc(&dw, wbytes) != cudaSuccess) { cudaFree(ds); cudaFree(did); cudaFree(dsub); return -1; }
    if (out_final_c) {
        if (cudaMalloc(&dc, 4ULL * (size_t)n_streams * sizeof(uint32_t)) != cudaSuccess) {
            cudaFree(ds); cudaFree(did); cudaFree(dsub); cudaFree(dw); return -1;
        }
    }
    cudaMemcpy(ds, seeds, (size_t)n_streams * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(did, stream_ids, (size_t)n_streams * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dsub, substreams, (size_t)n_streams * sizeof(uint32_t), cudaMemcpyHostToDevice);
    int grid = (n_streams + block_dim - 1) / block_dim;
    init_and_gen_blocks_kernel<<<grid, block_dim>>>(ds, did, dsub, n_streams, n_blocks, dw, dc);
    cudaError_t err = cudaDeviceSynchronize();
    cudaMemcpy(out_words, dw, wbytes, cudaMemcpyDeviceToHost);
    if (out_final_c) {
        cudaMemcpy(out_final_c, dc, 4ULL * (size_t)n_streams * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaFree(dc);
    }
    cudaFree(ds); cudaFree(did); cudaFree(dsub); cudaFree(dw);
    return err == cudaSuccess ? 0 : -1;
}

int p21_val_philox_counter_steps(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                                 uint32_t k0, uint32_t k1, int n_steps,
                                 uint32_t *out_words, uint32_t *out_ctrs) {
    uint32_t *dw = nullptr, *dc = nullptr;
    size_t bytes = 4ULL * (size_t)n_steps * sizeof(uint32_t);
    if (cudaMalloc(&dw, bytes) != cudaSuccess) return -1;
    if (cudaMalloc(&dc, bytes) != cudaSuccess) { cudaFree(dw); return -1; }
    counter_step_kernel<<<1, 1>>>(c0, c1, c2, c3, k0, k1, n_steps, dw, dc);
    cudaError_t err = cudaDeviceSynchronize();
    cudaMemcpy(out_words, dw, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(out_ctrs, dc, bytes, cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dc);
    return err == cudaSuccess ? 0 : -1;
}

int p21_val_sample_uniform(uint64_t seed, uint32_t substream, int draws_per_thread,
                           size_t n_threads, double *out) {
    size_t total = n_threads * (size_t)draws_per_thread;
    double *dout = nullptr;
    if (cudaMalloc(&dout, total * sizeof(double)) != cudaSuccess) return -1;
    int grid = (int)((n_threads + 255) / 256);
    sample_uniform_kernel<<<grid, 256>>>(seed, substream, draws_per_thread, n_threads, dout);
    cudaError_t err = cudaDeviceSynchronize();
    cudaMemcpy(out, dout, total * sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(dout);
    return err == cudaSuccess ? 0 : -1;
}

int p21_val_sample_gaussian(uint64_t seed, uint32_t substream, int draws_per_thread,
                            size_t n_threads, double *out) {
    size_t total = n_threads * (size_t)draws_per_thread;
    double *dout = nullptr;
    if (cudaMalloc(&dout, total * sizeof(double)) != cudaSuccess) return -1;
    int grid = (int)((n_threads + 255) / 256);
    sample_gaussian_kernel<<<grid, 256>>>(seed, substream, draws_per_thread, n_threads, dout);
    cudaError_t err = cudaDeviceSynchronize();
    cudaMemcpy(out, dout, total * sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(dout);
    return err == cudaSuccess ? 0 : -1;
}

int p21_val_sample_gaussian_tail(uint64_t seed, uint32_t substream, double a, int draws_per_thread,
                                 size_t n_threads, double *out) {
    size_t total = n_threads * (size_t)draws_per_thread;
    double *dout = nullptr;
    if (cudaMalloc(&dout, total * sizeof(double)) != cudaSuccess) return -1;
    int grid = (int)((n_threads + 255) / 256);
    sample_gaussian_tail_kernel<<<grid, 256>>>(seed, substream, a, draws_per_thread, n_threads, dout);
    cudaError_t err = cudaDeviceSynchronize();
    cudaMemcpy(out, dout, total * sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(dout);
    return err == cudaSuccess ? 0 : -1;
}

int p21_val_sample_poisson(uint64_t seed, uint32_t substream, double lam, int draws_per_thread,
                           size_t n_threads, int *out) {
    size_t total = n_threads * (size_t)draws_per_thread;
    int *dout = nullptr;
    if (cudaMalloc(&dout, total * sizeof(int)) != cudaSuccess) return -1;
    int grid = (int)((n_threads + 255) / 256);
    sample_poisson_kernel<<<grid, 256>>>(seed, substream, lam, draws_per_thread, n_threads, dout);
    cudaError_t err = cudaDeviceSynchronize();
    cudaMemcpy(out, dout, total * sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(dout);
    return err == cudaSuccess ? 0 : -1;
}

}  // extern "C"
