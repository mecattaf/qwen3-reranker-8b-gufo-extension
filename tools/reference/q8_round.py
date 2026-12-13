#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""GGUF Q8_0 rounding in numpy, the twin of src/q8/q8_quantize.cpp.

Layout: blocks of 32 values along the last (input) axis, each {binary16 d;
int8 q[32]}, 34 bytes. Formula of ggml quantize_row_q8_0_ref: amax over the
block; d = amax / 127 in float32; id = 1 / d (0 when d is 0); q = roundf(x * id)
with the unrounded d (half away from zero); d is stored as binary16
(round to nearest even).
"""
import numpy as np

BLOCK = 32
BLOCK_BYTES = 34


def roundf(v):
    """C roundf: half away from zero (numpy rint would round half to even)."""
    v = np.asarray(v, dtype=np.float32)
    t = np.trunc(v)
    frac = v - t  # exact for every float32
    return t + (frac >= 0.5).astype(np.float32) - (frac <= -0.5).astype(np.float32)


def q8_0_blocks(x):
    """x: float32 [rows, cols], cols % 32 == 0.

    Returns (bytes, dequantized float32 [rows, cols]); the bytes are the
    row-major concatenation of 34-byte blocks.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] % BLOCK:
        raise ValueError("x must be [rows, cols] with cols a multiple of 32")
    rows, cols = x.shape
    b = x.reshape(rows, cols // BLOCK, BLOCK)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        amax = np.abs(b).max(axis=2)
        d = (amax / np.float32(127.0)).astype(np.float32)
        idv = np.where(d != 0, np.float32(1.0) / d, np.float32(0.0)).astype(np.float32)
        q = roundf(b * idv[:, :, None])
    q = q.astype(np.int8)
    d16 = d.astype(np.float16)
    out = np.empty((rows, cols // BLOCK, BLOCK_BYTES), dtype=np.uint8)
    out[:, :, 0:2] = d16.view(np.uint8).reshape(rows, cols // BLOCK, 2)
    out[:, :, 2:] = q.view(np.uint8)
    deq = (d16.astype(np.float32)[:, :, None] * q.astype(np.float32)).reshape(rows, cols)
    return out.tobytes(), deq.astype(np.float32)
