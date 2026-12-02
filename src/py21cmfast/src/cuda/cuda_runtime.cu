/*
 * CUDA Runtime & Process Lifecycle Management
 *
 * Multiprocessing policy:
 *   - `multiprocessing` "spawn" (fresh process per worker) is the recommended and
 *     supported multi-worker execution mode.
 *   - Arbitrary multi-threaded `fork()` after CUDA driver/runtime initialization is
 *     NOT supported: CUDA driver internal locks and GCC `libgomp` OpenMP thread
 *     pools are not fork-safe (and this runtime layer does not fix `libgomp`'s
 *     own post-fork deadlock when N_THREADS > 1).
 *   - However, if a process forks after calling ANY CUDA runtime probe or init
 *     API (including `p21_cuda_is_available()`, partial init failure, full init,
 *     or post-cleanup), the child process detects fork lock-free via
 *     `pthread_atfork` + recorded PID, avoids acquiring `g_runtime_mu` if needed,
 *     never invokes CUDA driver/runtime APIs on inherited handles, and safely
 *     falls back to CPU.
 */

#include <atomic>
#include <pthread.h>
#include <string.h>
#include <unistd.h>

#include "cuda_common.cuh"

namespace {

pthread_mutex_t g_runtime_mu = PTHREAD_MUTEX_INITIALIZER;
pthread_once_t g_atfork_once = PTHREAD_ONCE_INIT;

P21CudaStats g_stats = {};
std::atomic<int> g_enabled{0};
std::atomic<int> g_fast_halo_sampler{0};
std::atomic<pid_t> g_cuda_touched_pid{(pid_t)-1};
std::atomic<bool> g_fork_disabled{false};

bool g_initialized = false;
cudaStream_t g_stream = nullptr;
int g_device_id = -1;
int g_sm_count = 0;
size_t g_total_mem_bytes = 0;

struct PthreadLockGuard {
    pthread_mutex_t *mu;
    explicit PthreadLockGuard(pthread_mutex_t *m) : mu(m) { pthread_mutex_lock(mu); }
    ~PthreadLockGuard() { pthread_mutex_unlock(mu); }
    PthreadLockGuard(const PthreadLockGuard &) = delete;
    PthreadLockGuard &operator=(const PthreadLockGuard &) = delete;
};

void reset_child_stats_locked(void) {
    memset(&g_stats, 0, sizeof(g_stats));
    g_stats.compiled = 1;
    g_stats.enabled = g_enabled.load(std::memory_order_relaxed);
    g_stats.device_id = -1;
}

void atfork_prepare(void) { pthread_mutex_lock(&g_runtime_mu); }

void atfork_parent(void) { pthread_mutex_unlock(&g_runtime_mu); }

void atfork_child(void) {
    if (g_cuda_touched_pid.load(std::memory_order_relaxed) != (pid_t)-1) {
        g_fork_disabled.store(true, std::memory_order_relaxed);
    }
    g_initialized = false;
    g_stream = nullptr;
    g_device_id = -1;
    g_sm_count = 0;
    g_total_mem_bytes = 0;
    reset_child_stats_locked();
    pthread_mutex_unlock(&g_runtime_mu);
}

void register_atfork_handlers(void) {
    (void)pthread_atfork(atfork_prepare, atfork_parent, atfork_child);
}

void ensure_atfork_registered(void) { (void)pthread_once(&g_atfork_once, register_atfork_handlers); }

__attribute__((constructor)) void p21_cuda_runtime_ctor(void) { ensure_atfork_registered(); }

bool is_forked_child_fast(void) {
    if (g_fork_disabled.load(std::memory_order_acquire)) {
        return true;
    }
    const pid_t touched = g_cuda_touched_pid.load(std::memory_order_acquire);
    if (touched != (pid_t)-1 && touched != getpid()) {
        g_fork_disabled.store(true, std::memory_order_release);
        return true;
    }
    return false;
}

void mark_cuda_touched_locked(pid_t pid) {
    ensure_atfork_registered();
    if (g_cuda_touched_pid.load(std::memory_order_relaxed) == (pid_t)-1) {
        g_cuda_touched_pid.store(pid, std::memory_order_release);
    }
}

}  // namespace

bool p21_cuda_is_forked_child(void) { return is_forked_child_fast(); }

P21CudaStats *p21_cuda_stats_mut(void) { return &g_stats; }

void p21_cuda_stats_add_d2h(size_t nbytes) {
    g_stats.registry_d2h_bytes += (unsigned long long int)nbytes;
}

int p21_cuda_current_device(void) { return g_device_id; }

size_t p21_cuda_total_mem_bytes(void) { return g_total_mem_bytes; }

cudaStream_t p21_cuda_stream(void) { return g_stream; }

bool p21_cuda_ensure_init(void) {
    if (is_forked_child_fast()) {
        return false;
    }
    ensure_atfork_registered();
    PthreadLockGuard lock(&g_runtime_mu);
    const pid_t pid = getpid();
    if (is_forked_child_fast()) {
        /* Forked child after parent CUDA runtime use: disable CUDA safely and fall back to CPU. */
        g_initialized = false;
        g_stream = nullptr;
        g_device_id = -1;
        g_sm_count = 0;
        return false;
    }
    if (g_initialized) {
        return true;
    }

    /* Record PID before the very first CUDA Runtime API call so availability probes
     * and partial initialization failures still mark the process as having touched CUDA. */
    mark_cuda_touched_locked(pid);

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        cudaGetLastError();
        return false;
    }

    int dev = 0;
    if (!P21_CUDA_OK(cudaGetDevice(&dev))) {
        return false;
    }
    if (!P21_CUDA_OK(cudaSetDevice(dev))) {
        return false;
    }

    int sm_count = 0;
    if (!P21_CUDA_OK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev))) {
        sm_count = 0;
    }

    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (!P21_CUDA_OK(cudaMemGetInfo(&free_bytes, &total_bytes))) {
        total_bytes = 0;
    }

    cudaStream_t stream = nullptr;
    if (!P21_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking))) {
        return false;
    }

    p21_cuda_pool_init(dev);

    g_device_id = dev;
    g_sm_count = sm_count;
    g_total_mem_bytes = total_bytes;
    g_stream = stream;
    g_initialized = true;
    return true;
}

extern "C" {

int p21_cuda_is_compiled(void) { return 1; }

int p21_cuda_is_available(void) {
    if (is_forked_child_fast()) {
        return 0;
    }
    ensure_atfork_registered();
    PthreadLockGuard lock(&g_runtime_mu);
    if (is_forked_child_fast()) {
        return 0;
    }
    /* Probe initializes CUDA runtime driver state; record PID before calling it. */
    mark_cuda_touched_locked(getpid());

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return count > 0 ? 1 : 0;
}

void p21_cuda_set_enabled(int enabled) {
    g_enabled.store(enabled ? 1 : 0, std::memory_order_release);
}

int p21_cuda_get_enabled(void) { return g_enabled.load(std::memory_order_acquire); }

void p21_cuda_set_fast_halo_sampler(int enabled) {
    g_fast_halo_sampler.store(enabled ? 1 : 0, std::memory_order_release);
}

int p21_cuda_get_fast_halo_sampler(void) {
    return g_fast_halo_sampler.load(std::memory_order_acquire);
}

void p21_cuda_reset_stats(void) {
    if (is_forked_child_fast()) {
        return;
    }
    ensure_atfork_registered();
    PthreadLockGuard lock(&g_runtime_mu);
    if (is_forked_child_fast()) {
        reset_child_stats_locked();
        return;
    }
    memset(&g_stats, 0, sizeof(g_stats));
    g_stats.compiled = 1;
    g_stats.enabled = g_enabled.load(std::memory_order_relaxed);
    g_stats.device_id = g_device_id;
    g_stats.sm_count = g_sm_count;
    g_stats.total_mem_bytes = (unsigned long long int)g_total_mem_bytes;
}

void p21_cuda_get_stats(P21CudaStats *out) {
    if (!out) {
        return;
    }
    if (is_forked_child_fast()) {
        memset(out, 0, sizeof(*out));
        out->compiled = 1;
        out->enabled = g_enabled.load(std::memory_order_relaxed);
        out->device_id = -1;
        return;
    }
    ensure_atfork_registered();
    PthreadLockGuard lock(&g_runtime_mu);
    if (is_forked_child_fast()) {
        memset(out, 0, sizeof(*out));
        out->compiled = 1;
        out->enabled = g_enabled.load(std::memory_order_relaxed);
        out->device_id = -1;
        return;
    }
    *out = g_stats;
    out->compiled = 1;
    out->enabled = g_enabled.load(std::memory_order_relaxed);
    out->device_id = g_device_id;
    out->sm_count = g_sm_count;
    out->total_mem_bytes = (unsigned long long int)g_total_mem_bytes;
    if (g_initialized) {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
            out->free_mem_bytes = (unsigned long long int)free_bytes;
            out->total_mem_bytes = (unsigned long long int)total_bytes;
        } else {
            cudaGetLastError();
        }
    }
}

void p21_cuda_cleanup(void) {
    if (is_forked_child_fast()) {
        return;
    }
    {
        PthreadLockGuard lock(&g_runtime_mu);
        if (is_forked_child_fast()) {
            g_initialized = false;
            g_stream = nullptr;
            g_device_id = -1;
            g_sm_count = 0;
            return;
        }
    }
    p21_cuda_registry_clear();
    p21_cuda_spin_temp_cleanup();
    p21_cuda_ionization_cleanup();
    p21_cuda_fft_clear_cache();
    p21_cuda_pool_trim();

    PthreadLockGuard lock(&g_runtime_mu);
    if (is_forked_child_fast()) {
        return;
    }
    if (g_initialized) {
        if (g_stream) {
            cudaStreamSynchronize(g_stream);
            cudaStreamDestroy(g_stream);
            g_stream = nullptr;
        }
        g_initialized = false;
    }
    g_device_id = -1;
    g_sm_count = 0;
    /* Keep g_cuda_touched_pid set so any future fork() after cleanup still sees CUDA was used. */
}

}  // extern "C"
