/**
 * qibo_ane.h — Qibo ANE Backend C API
 *
 * Thin, stable C wrapper around Apple Neural Engine private APIs.
 * Provides matrix multiplication, convolution, and delta weight update
 * for training. Based on Orion (mechramc/Orion) and 0xSojalSec/ANE.
 *
 * Key features:
 *   - Delta compilation: reload weights without recompiling (8.5x faster)
 *   - Built-in retry with GPU fallback signal
 *   - FP16 precision with FP32 interface (auto-conversion)
 *   - Benchmark mode for cost model profiling
 */

#ifndef QIBO_ANE_H
#define QIBO_ANE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Opaque types ──────────────────────────────────────────────── */

typedef struct QiboANEContext QiboANEContext;
typedef struct QiboANEProgram QiboANEProgram;

/* ── Error codes ───────────────────────────────────────────────── */

typedef enum {
    QIBO_ANE_OK = 0,
    QIBO_ANE_ERR_UNAVAILABLE = -1,   /* ANE not available on this system */
    QIBO_ANE_ERR_COMPILE = -2,        /* MIL compilation failed */
    QIBO_ANE_ERR_LOAD = -3,           /* Program load failed */
    QIBO_ANE_ERR_EVAL = -4,           /* Evaluation failed */
    QIBO_ANE_ERR_MEMORY = -5,         /* IOSurface allocation failed */
    QIBO_ANE_ERR_SHAPE = -6,          /* Invalid tensor shape */
    QIBO_ANE_ERR_TIMEOUT = -7,        /* Operation timed out */
    QIBO_ANE_ERR_RETRIES_EXHAUSTED = -8, /* All retries failed */
} QiboANEError;

/* ── Benchmark result ──────────────────────────────────────────── */

typedef struct {
    double compile_ms;    /* Time to compile (full) or 0 for delta */
    double load_ms;       /* Time to load weights */
    double eval_ms;       /* Time per evaluation (mean of N iters) */
    double eval_min_ms;   /* Minimum eval time */
    double eval_max_ms;   /* Maximum eval time */
    double total_ms;      /* Total wall time */
    double gflops;        /* Achieved GFLOPS (FP16) */
    int    iters;         /* Number of eval iterations */
    int    retries;       /* Number of retries needed */
    bool   success;       /* true if all evals succeeded */
} QiboANEBenchmark;

/* ── Lifecycle ─────────────────────────────────────────────────── */

/**
 * Initialize the ANE runtime. Must be called once before any other
 * qibo_ane_* function. Thread-safe (idempotent).
 *
 * @return QIBO_ANE_OK on success, QIBO_ANE_ERR_UNAVAILABLE if ANE
 *         frameworks cannot be loaded.
 */
QiboANEError qibo_ane_init(void);

/**
 * Check if ANE is available on this system.
 * @return true if ANE private frameworks loaded successfully.
 */
bool qibo_ane_is_available(void);

/**
 * Get human-readable error string.
 */
const char* qibo_ane_error_string(QiboANEError err);

/* ── Program compilation ───────────────────────────────────────── */

/**
 * Compile a MIL program with weight blobs into an ANE program.
 *
 * @param mil_text      Null-terminated MIL program source.
 * @param weight_paths  Array of weight file paths (relative to model root).
 * @param weight_datas  Array of NSData* for each weight blob.
 * @param num_weights   Number of weight blobs.
 * @param tag           Debug tag (may be NULL).
 * @param out_prog      Output: compiled program handle.
 * @return QIBO_ANE_OK or error code.
 */
QiboANEError qibo_ane_compile(
    const char* mil_text,
    const char** weight_paths,
    const void** weight_datas,
    const size_t* weight_sizes,
    int num_weights,
    const char* tag,
    QiboANEProgram** out_prog
);

/**
 * Delta-update: reload weights into an existing program without
 * recompilation. This is the key optimization — ~494ms vs ~4200ms.
 *
 * Implementation: unload → overwrite weight files on disk → reload.
 * Does NOT call ANECCompile().
 *
 * @param prog          Existing compiled program.
 * @param weight_paths  Same keys as original compilation.
 * @param weight_datas  New weight data.
 * @param weight_sizes  New weight sizes (must match original).
 * @param num_weights   Number of weight blobs.
 * @return QIBO_ANE_OK or error code.
 */
QiboANEError qibo_ane_delta_update(
    QiboANEProgram* prog,
    const char** weight_paths,
    const void** weight_datas,
    const size_t* weight_sizes,
    int num_weights
);

/**
 * Create a NEW ANE program with patched weights from a donor's
 * compiled artifacts (net.plist). Skips compileWithQoS: entirely —
 * only calls loadWithQoS:. Does NOT increment g_compile_count.
 *
 * This is the foundation of ANE weight double-buffering:
 * Buffer A runs current step while Buffer B is patched in background.
 *
 * @param donor         Previously compiled ANE program (provides net.plist).
 * @param mil_text      Same MIL text used to compile the donor.
 * @param weight_paths  Weight BLOBFILE paths.
 * @param weight_datas  New weight data.
 * @param weight_sizes  New weight sizes.
 * @param num_weights   Number of weight blobs.
 * @param tag           Debug tag (may be NULL).
 * @param out_prog      Output: new program handle (caller releases).
 * @return QIBO_ANE_OK or error code.
 */
QiboANEError qibo_ane_patch_weights(
    QiboANEProgram* donor,
    const char* mil_text,
    const char** weight_paths,
    const void** weight_datas,
    const size_t* weight_sizes,
    int num_weights,
    const char* tag,
    QiboANEProgram** out_prog
);

/* ── Program cache ──────────────────────────────────────────────── */

/** Cache key: (kernel_name, layer_idx, weights_id, bucket). */
typedef struct {
    const char* kernel_name;
    int         layer_idx;
    const char* weights_id;
    int         bucket;
} QiboANECacheKey;

/** Look up a cached program. Returns NULL on miss. Caller must NOT release. */
QiboANEProgram* qibo_ane_cache_lookup(QiboANECacheKey key);

/** Store a program in the cache. Cache takes ownership. */
void qibo_ane_cache_store(QiboANECacheKey key, QiboANEProgram* prog);

/** Evict all cached programs for a given weights_id. */
void qibo_ane_cache_evict(const char* weights_id);

/** Clear the entire program cache. */
void qibo_ane_cache_clear(void);

/** Number of programs currently cached. */
int  qibo_ane_cache_size(void);

/* ── Weight ID tracking ─────────────────────────────────────────── */

/** Generate next training step weight ID ("step_00000001", ...).
 *  Thread-safe. Returns pointer to static buffer — copy if needed. */
const char* qibo_ane_weights_id_next_step(void);

/** Reset training step counter (e.g., after loading checkpoint). */
void qibo_ane_weights_id_reset(int start_step);

/** Get current training step number. */
int  qibo_ane_weights_id_current_step(void);

/**
 * Evaluate a compiled ANE program with given inputs/outputs.
 *
 * @param prog         Compiled program.
 * @param inputs       Array of input data pointers (FP32, row-major).
 * @param input_sizes  Byte sizes of each input.
 * @param num_inputs   Number of inputs.
 * @param outputs      Array of output buffers (pre-allocated, FP32).
 * @param output_sizes Byte sizes of each output.
 * @param num_outputs  Number of outputs.
 * @return QIBO_ANE_OK or error code.
 */
QiboANEError qibo_ane_eval(
    QiboANEProgram* prog,
    const float** inputs,
    const size_t* input_sizes,
    int num_inputs,
    float** outputs,
    const size_t* output_sizes,
    int num_outputs
);

/**
 * Release a compiled program and free all resources.
 */
void qibo_ane_release(QiboANEProgram* prog);

/* ── Convenience: single-operator API ──────────────────────────── */

/**
 * Matrix multiplication C = A × B on ANE.
 * A: [M, K], B: [K, N], C: [M, N] — all FP32 row-major.
 * Internally converts to FP16, runs 1×1 conv on ANE, converts back.
 *
 * @return QIBO_ANE_OK or error. On error, C is unchanged.
 */
QiboANEError qibo_ane_matmul(
    const float* A, int M, int K,
    const float* B, int N,
    float* C
);

/**
 * 2D Convolution y = conv(x, w) on ANE.
 * x: [C_in, H, W], w: [C_out, C_in, Kh, Kw], y: [C_out, H_out, W_out]
 * FP32 interface with internal FP16 conversion.
 */
QiboANEError qibo_ane_conv2d(
    const float* x, int C_in, int H, int W,
    const float* w, int C_out, int Kh, int Kw,
    float* y, int H_out, int W_out
);

/* ── Benchmarking ──────────────────────────────────────────────── */

/**
 * Benchmark a matrix multiplication on ANE.
 * Runs warmup + N iterations, returns timing stats.
 *
 * @param M, K, N  Matrix dimensions: A[M,K] × B[K,N] = C[M,N]
 * @param iters    Number of benchmark iterations (>= 10).
 * @param out      Output benchmark result (must not be NULL).
 * @return QIBO_ANE_OK or error.
 */
QiboANEError qibo_ane_bench_matmul(
    int M, int K, int N,
    int iters,
    QiboANEBenchmark* out
);

/**
 * Benchmark a convolution on ANE.
 */
QiboANEError qibo_ane_bench_conv2d(
    int C_in, int H, int W,
    int C_out, int Kh, int Kw,
    int iters,
    QiboANEBenchmark* out
);

/**
 * Get the total number of ANE compilations this process has done.
 * Useful for tracking approach to the ~119 compile limit.
 */
int qibo_ane_compile_count(void);

/**
 * Get ANE device info string (e.g., "M4, 16 cores, H16 family").
 */
const char* qibo_ane_device_info(void);

/* ── Retry / fallback configuration ────────────────────────────── */

/**
 * Set maximum retries for ANE operations (default: 2).
 */
void qibo_ane_set_max_retries(int max_retries);

/**
 * Set timeout multiplier for ANE operations (default: 3.0x expected).
 */
void qibo_ane_set_timeout_multiplier(double multiplier);

/**
 * Enable/disable automatic GPU fallback on persistent failure.
 */
void qibo_ane_set_fallback_enabled(bool enabled);

#ifdef __cplusplus
}
#endif

#endif /* QIBO_ANE_H */
