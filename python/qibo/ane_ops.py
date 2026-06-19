"""
Qibo ANE Operations — Python bindings to libqibo_ane.dylib via ctypes.

Provides:
  - ane_matmul(A, B) → C   (FP32 interface, ANE FP16 compute)
  - ane_conv2d(x, w) → y
  - ane_delta_update(prog, weights)   (Orion-style weight reload)
  - benchmark_matmul(M, K, N) → dict
"""

import ctypes
import os
import platform
from pathlib import Path
from typing import Optional, Dict, Tuple
import numpy as np

# ── Library loading ──────────────────────────────────────────────

_DYLIB_PATH = Path(__file__).parent.parent.parent / "ane" / "build" / "libqibo_ane.dylib"

_lib = None
_available = False


def _load_library():
    """Lazy-load the ANE C library."""
    global _lib, _available
    if _lib is not None:
        return

    # Only load on Apple Silicon
    if platform.machine() != "arm64" or platform.system() != "Darwin":
        _available = False
        return

    lib_path = str(_DYLIB_PATH.resolve())
    if not os.path.exists(lib_path):
        print(f"Qibo ANE: {lib_path} not found — ANE disabled")
        _available = False
        return

    try:
        _lib = ctypes.CDLL(lib_path)
        _available = True
    except OSError as e:
        print(f"Qibo ANE: failed to load {lib_path}: {e}")
        _available = False
        return

    # ── Function signatures ───────────────────────────────────
    # qibo_ane_init() → int
    _lib.qibo_ane_init.restype = ctypes.c_int

    # qibo_ane_is_available() → bool
    _lib.qibo_ane_is_available.restype = ctypes.c_bool

    # qibo_ane_compile_count() → int
    _lib.qibo_ane_compile_count.restype = ctypes.c_int

    # qibo_ane_device_info() → const char*
    _lib.qibo_ane_device_info.restype = ctypes.c_char_p

    # qibo_ane_matmul(A, M, K, B, N, C) → int
    _lib.qibo_ane_matmul.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    _lib.qibo_ane_matmul.restype = ctypes.c_int

    # qibo_ane_bench_matmul(M, K, N, iters, *bench) → int
    _lib.qibo_ane_bench_matmul.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    _lib.qibo_ane_bench_matmul.restype = ctypes.c_int

    # qibo_ane_compile(mil, paths, datas, sizes, n, tag, out) → int
    _lib.qibo_ane_compile.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_int, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    _lib.qibo_ane_compile.restype = ctypes.c_int

    # qibo_ane_eval(prog, inputs, input_sizes, num_in, outputs, output_sizes, num_out) → int
    _lib.qibo_ane_eval.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ctypes.POINTER(ctypes.c_size_t), ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ctypes.POINTER(ctypes.c_size_t), ctypes.c_int,
    ]
    _lib.qibo_ane_eval.restype = ctypes.c_int

    # qibo_ane_conv2d ⟶ not bound yet (complex arg types), use ane_matmul for now

    # qibo_ane_delta_update(prog, paths, datas, sizes, n) → int
    _lib.qibo_ane_delta_update.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_int,
    ]
    _lib.qibo_ane_delta_update.restype = ctypes.c_int

    # qibo_ane_patch_weights(donor, mil, paths, datas, sizes, n, tag, out) → int
    _lib.qibo_ane_patch_weights.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_int, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    _lib.qibo_ane_patch_weights.restype = ctypes.c_int

    # qibo_ane_release(prog) → void
    _lib.qibo_ane_release.argtypes = [ctypes.c_void_p]
    _lib.qibo_ane_release.restype = None

    # qibo_ane_cache_lookup(key) → c_void_p
    _lib.qibo_ane_cache_lookup.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
    ]
    _lib.qibo_ane_cache_lookup.restype = ctypes.c_void_p

    # qibo_ane_cache_store(kname, layer, wid, bucket, prog) → void
    _lib.qibo_ane_cache_store.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_void_p,
    ]
    _lib.qibo_ane_cache_store.restype = None

    # qibo_ane_cache_evict(weights_id) → void
    _lib.qibo_ane_cache_evict.argtypes = [ctypes.c_char_p]
    _lib.qibo_ane_cache_evict.restype = None

    # qibo_ane_cache_clear() → void
    _lib.qibo_ane_cache_clear.argtypes = []
    _lib.qibo_ane_cache_clear.restype = None

    # qibo_ane_cache_size() → int
    _lib.qibo_ane_cache_size.restype = ctypes.c_int

    # qibo_ane_weights_id_next_step() → const char*
    _lib.qibo_ane_weights_id_next_step.restype = ctypes.c_char_p

    # qibo_ane_weights_id_reset(start) → void
    _lib.qibo_ane_weights_id_reset.argtypes = [ctypes.c_int]
    _lib.qibo_ane_weights_id_reset.restype = None

    # qibo_ane_weights_id_current_step() → int
    _lib.qibo_ane_weights_id_current_step.restype = ctypes.c_int

    # Initialize ANE
    err = _lib.qibo_ane_init()
    if err != 0:
        print(f"Qibo ANE: init failed (code {err})")
        _available = False
    else:
        info = _lib.qibo_ane_device_info()
        print(f"Qibo ANE: initialized — {info.decode() if info else 'unknown'}")


def is_available() -> bool:
    """Check if ANE is available."""
    if _lib is None:
        _load_library()
    return _available


# ── Public API ──────────────────────────────────────────────────

def ane_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Matrix multiplication on ANE: C = A @ B.

    Args:
        A: [M, K] float32 array
        B: [K, N] float32 array

    Returns:
        C: [M, N] float32 array

    Raises:
        RuntimeError: if ANE is unavailable or evaluation fails.
    """
    if _lib is None:
        _load_library()
    if not _available:
        raise RuntimeError("ANE not available")

    A = np.ascontiguousarray(A, dtype=np.float32)
    B = np.ascontiguousarray(B, dtype=np.float32)

    M, K = A.shape
    K2, N = B.shape
    if K != K2:
        raise ValueError(f"Shape mismatch: A[{M},{K}] @ B[{K2},{N}]")

    C = np.zeros((M, N), dtype=np.float32)

    a_ptr = A.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    b_ptr = B.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    c_ptr = C.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    err = _lib.qibo_ane_matmul(a_ptr, M, K, b_ptr, N, c_ptr)
    if err != 0:
        raise RuntimeError(f"ANE matmul failed: error code {err}")

    return C


def ane_conv2d(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    2D Convolution on ANE (valid padding, stride 1).

    Args:
        x: [C_in, H, W] float32
        w: [C_out, C_in, Kh, Kw] float32

    Returns:
        y: [C_out, H_out, W_out] float32
    """
    if _lib is None:
        _load_library()
    if not _available:
        raise RuntimeError("ANE not available")

    x = np.ascontiguousarray(x, dtype=np.float32)
    w = np.ascontiguousarray(w, dtype=np.float32)

    C_in, H, W = x.shape
    C_out, C_in2, Kh, Kw = w.shape
    if C_in != C_in2:
        raise ValueError(f"Channel mismatch: x[{C_in}] vs w[{C_in2}]")

    H_out = H - Kh + 1
    W_out = W - Kw + 1
    y = np.zeros((C_out, H_out, W_out), dtype=np.float32)

    # qibo_ane_conv2d(x, C_in, H, W, w, C_out, Kh, Kw, y, H_out, W_out)
    x_ptr = x.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    w_ptr = w.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    y_ptr = y.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    err = _lib.qibo_ane_conv2d(
        x_ptr, C_in, H, W,
        w_ptr, C_out, Kh, Kw,
        y_ptr, H_out, W_out,
    )
    if err != 0:
        raise RuntimeError(f"ANE conv2d failed: error code {err}")

    return y


class QiboANEBenchmark(ctypes.Structure):
    """Mirror of QiboANEBenchmark struct."""
    _fields_ = [
        ("compile_ms",  ctypes.c_double),
        ("load_ms",     ctypes.c_double),
        ("eval_ms",     ctypes.c_double),
        ("eval_min_ms", ctypes.c_double),
        ("eval_max_ms", ctypes.c_double),
        ("total_ms",    ctypes.c_double),
        ("gflops",      ctypes.c_double),
        ("iters",       ctypes.c_int),
        ("retries",     ctypes.c_int),
        ("success",     ctypes.c_bool),
    ]


def benchmark_matmul(M: int, K: int, N: int, iters: int = 20) -> dict:
    """
    Benchmark matrix multiplication on ANE.

    Returns dict with keys: compile_ms, eval_ms, gflops, success, retries
    """
    if _lib is None:
        _load_library()
    if not _available:
        return {"success": False, "error": "ANE not available"}

    bench = QiboANEBenchmark()
    err = _lib.qibo_ane_bench_matmul(M, K, N, iters, ctypes.byref(bench))
    if err != 0:
        return {"success": False, "error": f"error code {err}"}

    return {
        key: getattr(bench, key)
        for key, _ in QiboANEBenchmark._fields_
    }


def ane_delta_update(prog_handle: int, weight_dict: Dict[str, np.ndarray]) -> bool:
    """
    Delta-compile: reload ANE weights without full recompilation.

    Args:
        prog_handle: Opaque program handle (c_void_p as int, from compile)
        weight_dict: {path: ndarray} mapping weight BLOBFILE paths to new data

    Returns:
        True on success.
    """
    if _lib is None:
        _load_library()
    if not _available:
        raise RuntimeError("ANE not available")

    n = len(weight_dict)
    if n == 0:
        return True

    # Build C arrays
    path_arr = (ctypes.c_char_p * n)()
    data_arr = (ctypes.c_void_p * n)()
    size_arr = (ctypes.c_size_t * n)()

    kept = []  # keep references alive
    for i, (path, arr) in enumerate(weight_dict.items()):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        kept.append(arr)
        path_arr[i] = path.encode("utf-8")
        data_arr[i] = arr.ctypes.data
        size_arr[i] = arr.nbytes

    err = _lib.qibo_ane_delta_update(
        ctypes.c_void_p(prog_handle),
        path_arr, data_arr, size_arr, n,
    )
    if err != 0:
        raise RuntimeError(f"ANE delta_update failed: error code {err}")
    return True


class _QiboANEProgram:
    """Minimal Python wrapper for QiboANEProgram* with auto-release."""
    def __init__(self, ptr: int):
        self._ptr = ptr
        import weakref
        weakref.finalize(self, _release_program, ptr)

    @property
    def ptr(self) -> int:
        return self._ptr


def _release_program(ptr: int):
    if ptr and _lib:
        _lib.qibo_ane_release(ctypes.c_void_p(ptr))


def ane_patch_weights(
    donor_ptr: int,
    mil_text: str,
    weight_dict: Dict[str, np.ndarray],
    tag: str = "",
) -> _QiboANEProgram:
    """
    Create a new ANE program by patching donor's net.plist with new weights.
    Skips compileWithQoS: entirely.

    Args:
        donor_ptr: Opaque program handle from an existing compile.
        mil_text: The same MIL text used to compile the donor.
        weight_dict: {path: ndarray} mapping weight BLOBFILE paths to new data.
        tag: Debug label for the new program.

    Returns:
        _QiboANEProgram wrapper (auto-released on GC).
    """
    if _lib is None:
        _load_library()
    if not _available:
        raise RuntimeError("ANE not available")

    n = len(weight_dict)
    path_arr = (ctypes.c_char_p * n)()
    data_arr = (ctypes.c_void_p * n)()
    size_arr = (ctypes.c_size_t * n)()

    kept = []
    for i, (path, arr) in enumerate(weight_dict.items()):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        kept.append(arr)
        path_arr[i] = path.encode("utf-8")
        data_arr[i] = arr.ctypes.data
        size_arr[i] = arr.nbytes

    out_ptr = ctypes.c_void_p(0)
    err = _lib.qibo_ane_patch_weights(
        ctypes.c_void_p(donor_ptr),
        mil_text.encode("utf-8"),
        path_arr, data_arr, size_arr, n,
        tag.encode("utf-8") if tag else None,
        ctypes.byref(out_ptr),
    )
    if err != 0:
        raise RuntimeError(f"ANE patch_weights failed: error code {err}")
    return _QiboANEProgram(out_ptr.value or 0)


def ane_cache_lookup(kernel_name: str, layer_idx: int,
                     weights_id: str, bucket: int) -> Optional[int]:
    """Look up cached ANE program. Returns pointer as int, or None."""
    if _lib is None: _load_library()
    if not _available: return None
    ptr = _lib.qibo_ane_cache_lookup(
        kernel_name.encode("utf-8"), layer_idx,
        weights_id.encode("utf-8"), bucket,
    )
    return ptr or None


def ane_cache_store(kernel_name: str, layer_idx: int,
                    weights_id: str, bucket: int, prog_ptr: int):
    """Store a program in the ANE cache."""
    if _lib is None: _load_library()
    if not _available: return
    _lib.qibo_ane_cache_store(
        kernel_name.encode("utf-8"), layer_idx,
        weights_id.encode("utf-8"), bucket,
        ctypes.c_void_p(prog_ptr),
    )


def ane_weights_id_next() -> str:
    """Get next training step weight ID."""
    if _lib is None: _load_library()
    if not _available: return "step_00000000"
    return _lib.qibo_ane_weights_id_next_step().decode("utf-8")


def get_compile_count() -> int:
    """Number of ANE compilations this process has done."""
    if _lib is None:
        _load_library()
    if not _available:
        return 0
    return _lib.qibo_ane_compile_count()
