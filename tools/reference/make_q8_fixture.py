#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Writes tests/fixtures/q8/{values.f32,values.bf16,blocks.q8,PROVENANCE.json}.

8,192 float32 values (256 blocks of 32) covering an all-zero block, exact .5
ties of both signs, blocks whose maximum is negative, float16-subnormal
scales, float32-subnormal elements, values near 3e4 and random normal data.
Usage: make_q8_fixture.py [output_dir]   (default tests/fixtures/q8)
"""
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q8_round import BLOCK, q8_0_blocks  # noqa: E402


def to_bf16_bits(x):
    """float32 -> bfloat16 bits, round to nearest even (finite inputs)."""
    u = x.view(np.uint32).astype(np.uint64)
    u = u + 0x7FFF + ((u >> 16) & 1)
    return (u >> 16).astype(np.uint16)


def build():
    rng = np.random.default_rng(20261213)
    blocks = []
    blocks.append(np.zeros(BLOCK, np.float32))  # 0: all zero
    # 1-2: exact ties with amax 127 (d = 1, id = 1): +-0.5, +-1.5, +-2.5 ...
    t = np.zeros(BLOCK, np.float32)
    t[0] = 127.0
    ties = [0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 126.5, -126.5, 63.5, -63.5, 0.49999997, -0.49999997]
    t[1:1 + len(ties)] = ties
    blocks.append(t)
    t = np.zeros(BLOCK, np.float32)
    t[0] = -127.0  # maximum magnitude negative
    t[1:1 + len(ties)] = ties[::-1]
    blocks.append(t)
    # 3: negative maximum with ties at d = 2 (x * 0.5 = n + .5)
    t = np.full(BLOCK, 0.0, np.float32)
    t[0] = -254.0
    t[1:9] = [1.0, -1.0, 3.0, -3.0, 5.0, -5.0, 253.0, -253.0]
    blocks.append(t)
    # 4: negative-only block
    blocks.append(-np.abs(rng.normal(size=BLOCK)).astype(np.float32) - 0.25)
    # float16-subnormal scales: d = amax / 127 below 6.1e-5
    blocks.append(rng.normal(size=BLOCK).astype(np.float32) * 1e-5)
    blocks.append(rng.normal(size=BLOCK).astype(np.float32) * 3e-6)
    blocks.append(rng.normal(size=BLOCK).astype(np.float32) * 1e-8)  # d underflows to 0 in fp16
    # float32-subnormal elements beside a normal maximum
    t = rng.normal(size=BLOCK).astype(np.float32)
    t[3] = np.float32(1e-40)
    t[4] = np.float32(-1e-42)
    blocks.append(t)
    # values near 3e4
    blocks.append((3e4 * (1 + 0.1 * rng.normal(size=BLOCK))).astype(np.float32))
    blocks.append((-3e4 * (1 + 0.1 * rng.normal(size=BLOCK))).astype(np.float32))
    t = rng.normal(size=BLOCK).astype(np.float32)
    t[7] = 3.0e4
    blocks.append(t)
    head = np.concatenate(blocks)
    n_random = 8192 - head.size
    scale = np.exp(rng.normal(size=n_random // BLOCK) * 1.5).astype(np.float32) * 0.02
    rand = (rng.normal(size=n_random).reshape(-1, BLOCK) * scale[:, None]).astype(np.float32)
    values = np.concatenate([head, rand.reshape(-1)]).astype(np.float32)
    assert values.size == 8192 and np.isfinite(values).all()
    return values


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "fixtures", "q8")
    os.makedirs(out, exist_ok=True)
    values = build()
    blob, _ = q8_0_blocks(values.reshape(1, -1))
    bf16 = to_bf16_bits(values)

    gguf_note = "ggml formula, gguf-py not available"
    try:
        import gguf  # noqa: F401
        from gguf.quants import GGMLQuantizationType, quantize
        ref = quantize(values.reshape(1, -1), GGMLQuantizationType.Q8_0)
        assert ref.tobytes() == blob, "gguf.quants.quantize(Q8_0) differs from q8_round.py"
        gguf_note = "gguf-py %s: gguf.quants.quantize(Q8_0) bytes equal" % getattr(gguf, "__version__", "unknown")
    except ImportError:
        pass

    files = {"values.f32": values.tobytes(), "values.bf16": bf16.tobytes(), "blocks.q8": blob}
    for name, data in files.items():
        with open(os.path.join(out, name), "wb") as f:
            f.write(data)
    prov = {
        "values": int(values.size),
        "blocks": int(values.size // BLOCK),
        "layout": "GGUF Q8_0: 34-byte blocks of 32 values, binary16 d first, int8 q",
        "formula": "d = amax/127 (float32); id = 1/d; q = roundf(x*id) half away from zero; d stored as binary16 RNE",
        "generator": "tools/reference/make_q8_fixture.py (numpy %s), seed 20261213" % np.__version__,
        "bf16": "values.bf16 is values.f32 rounded to bfloat16, nearest even, little-endian",
        "ggml_cross_check": gguf_note,
        "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    }
    with open(os.path.join(out, "PROVENANCE.json"), "w") as f:
        json.dump(prov, f, indent=2)
        f.write("\n")
    print(gguf_note)


if __name__ == "__main__":
    main()
