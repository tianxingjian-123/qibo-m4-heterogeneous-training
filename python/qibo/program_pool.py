"""
QiboANEProgramPool — Pre-compiled ANE program manager.

Eliminates per-call compilation overhead (~18ms → ~2ms delta update)
by pre-compiling ANE programs for known (M, K, N) shapes at startup.

Usage:
    pool = QiboANEProgramPool()
    pool.precompile([(768, 768, 768), (768, 768, 2048)])
    C = pool.matmul(A, B)  # uses pre-compiled program + delta update
"""

import ctypes
import numpy as np
from typing import Dict, List, Tuple, Optional

from . import ane_ops  # use module-level access for dynamic _lib


def _build_weight_blob(W: np.ndarray) -> bytes:
    """Build a BLOBFILE from weight matrix W (FP32 → FP16).
    W is [out_ch, in_ch] (e.g. [N, K] for matmul weight).
    Returns the complete blob bytes (128-byte header + FP16 data)."""
    out_ch, in_ch = W.shape
    wsize = out_ch * in_ch * 2  # FP16 bytes
    total = 128 + wsize
    buf = bytearray(total)
    # Global header
    buf[0] = 0x01
    buf[4] = 0x02
    # Chunk header at offset 64
    buf[64] = 0xEF; buf[65] = 0xBE; buf[66] = 0xAD; buf[67] = 0xDE
    buf[68] = 0x01
    # data_size at offset 72 (uint32 LE)
    import struct
    struct.pack_into('<I', buf, 72, wsize)
    # data_offset at offset 80 (uint32 LE)
    struct.pack_into('<I', buf, 80, 128)
    # FP16 data at offset 128
    fp16_view = np.frombuffer(buf, dtype=np.float16, count=out_ch*in_ch, offset=128)
    fp16_view[:] = W.astype(np.float16).ravel()
    return bytes(buf)


def _gen_matmul_mil(M: int, K: int, N: int) -> str:
    """Generate MIL text for a conv-based matmul.
    input: [1, K, 1, M], weight: [N, K, 1, 1], output: [1, N, 1, M]."""
    return (
        'program(1.3)\n'
        '[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, '
        '{"coremlc-version", "3505.4.1"}, {"coremltools-component-milinternal", ""}, '
        '{"coremltools-version", "9.0"}})]\n'
        '{\n'
        f'    func main<ios18>(tensor<fp16, [1, {K}, 1, {M}]> x) {{\n'
        '        string c_pad_type = const()[name = string("c_pad_type"), val = string("valid")];\n'
        '        tensor<int32, [2]> c_strides = const()[name = string("c_strides"), val = tensor<int32, [2]>([1, 1])];\n'
        '        tensor<int32, [4]> c_pad = const()[name = string("c_pad"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n'
        '        tensor<int32, [2]> c_dilations = const()[name = string("c_dilations"), val = tensor<int32, [2]>([1, 1])];\n'
        '        int32 c_groups = const()[name = string("c_groups"), val = int32(1)];\n'
        f'        tensor<fp16, [{N}, {K}, 1, 1]> W = const()[name = string("W"), '
        f'val = tensor<fp16, [{N}, {K}, 1, 1]>(BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64(64)))];\n'
        f'        tensor<fp16, [1, {N}, 1, {M}]> y = conv(dilations = c_dilations, groups = c_groups, '
        'pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = W, x = x);\n'
        '    } -> (y);\n'
        '}\n'
    )


class QiboANEProgramPool:
    """Pre-compiled ANE program cache keyed by (M, K, N) matmul shape."""

    def __init__(self):
        if ane_ops._lib is None:
            ane_ops._load_library()
        self._programs: Dict[Tuple[int, int, int], int] = {}  # shape → prog_ptr
        self._mil_texts: Dict[Tuple[int, int, int], bytes] = {}

    def precompile(self, shapes: List[Tuple[int, int, int]]):
        """Compile all expected shapes at startup.
        Each shape is (M, K, N) for matmul C[M,N] = A[M,K] @ B[K,N]."""
        for shape in shapes:
            M, K, N = shape
            if shape in self._programs:
                continue

            mil = _gen_matmul_mil(M, K, N)
            mil_bytes = mil.encode("utf-8")
            self._mil_texts[shape] = mil_bytes

            # Compile with random init weight
            W = np.random.randn(N, K).astype(np.float32)
            blob = _build_weight_blob(W)

            # Build C arrays for paths/datas/sizes
            path_arr = (ctypes.c_char_p * 1)()
            path_arr[0] = ctypes.c_char_p(b"@model_path/weights/weight.bin")
            data_arr = (ctypes.c_void_p * 1)()
            data_arr[0] = ctypes.cast(ctypes.c_char_p(blob), ctypes.c_void_p)
            size_arr = (ctypes.c_size_t * 1)()
            size_arr[0] = len(blob)

            out_ptr = ctypes.c_void_p(0)
            err = ane_ops._lib.qibo_ane_compile(
                ctypes.c_char_p(mil_bytes),
                path_arr, data_arr, size_arr,
                1, ctypes.c_char_p(b"pool"),
                ctypes.byref(out_ptr),
            )
            if err != 0:
                print(f"  QiboPool: precompile failed for {shape}: error {err}")
                continue

            self._programs[shape] = out_ptr.value
            print(f"  QiboPool: precompiled matmul [{M},{K}]@[{K},{N}]")

    def matmul(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """ANE matmul using patch_weights (donor net.plist copy + new weights).
        Uses proven patch_weights instead of delta_update since ANE bakes
        weights at compile time — in-place reload doesn't pick up changes.
        A: [M, K], B: [K, N] → C: [M, N]."""
        A = np.ascontiguousarray(A, dtype=np.float32)
        B = np.ascontiguousarray(B, dtype=np.float32)

        M, K = A.shape
        K2, N = B.shape
        if K != K2:
            raise ValueError(f"Shape mismatch: A[{M},{K}] @ B[{K2},{N}]")

        key = (M, K, N)
        if key not in self._programs:
            raise KeyError(f"No pre-compiled program for shape {key}.")

        donor_ptr = self._programs[key]
        mil = self._mil_texts[key]

        # Build new weight blob for conv: B^T [N, K]
        W_for_conv = B.T.copy()
        blob = _build_weight_blob(W_for_conv)

        path_arr = (ctypes.c_char_p * 1)()
        path_arr[0] = ctypes.c_char_p(b"@model_path/weights/weight.bin")
        data_arr = (ctypes.c_void_p * 1)()
        data_arr[0] = ctypes.cast(ctypes.c_char_p(blob), ctypes.c_void_p)
        size_arr = (ctypes.c_size_t * 1)()
        size_arr[0] = len(blob)

        # Use patch_weights: copies donor's net.plist + new weights → loadWithQoS
        new_ptr = ctypes.c_void_p(0)
        err = ane_ops._lib.qibo_ane_patch_weights(
            ctypes.c_void_p(donor_ptr),
            ctypes.c_char_p(mil),
            path_arr, data_arr, size_arr, 1,
            ctypes.c_char_p(b"pool_matmul"),
            ctypes.byref(new_ptr),
        )
        if err != 0:
            raise RuntimeError(f"ANE patch_weights failed: error {err}")

        # Eval the new program
        At = np.ascontiguousarray(A.T, dtype=np.float32)
        ane_out = np.zeros((N, M), dtype=np.float32)

        in_ptr = At.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        out_ptr = ane_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        in_size = ctypes.c_size_t(At.nbytes)
        out_size = ctypes.c_size_t(ane_out.nbytes)

        err2 = ane_ops._lib.qibo_ane_eval(
            ctypes.c_void_p(new_ptr.value),
            ctypes.byref(in_ptr), ctypes.byref(in_size), 1,
            ctypes.byref(out_ptr), ctypes.byref(out_size), 1,
        )
        # Release patched program (donor kept for reuse)
        ane_ops._lib.qibo_ane_release(ctypes.c_void_p(new_ptr.value))

        if err2 != 0:
            raise RuntimeError(f"ANE eval failed: error {err2}")

        return ane_out.T.copy()

    def __len__(self):
        return len(self._programs)
