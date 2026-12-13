// SPDX-License-Identifier: MIT
// Adapted from reax-gufo-extension ca57f02 (src/common/q8_quantize.hpp, MIT).
#pragma once
#include <cstddef>
#include <cstdint>

#include "q8_namespace.hpp"

namespace GUFOEXT_Q8_NS {

// GGUF Q8_0: blocks of 32 values along the input dimension = {binary16 d;
// int8 q[32]}, 34 bytes. Must equal ggml quantize_row_q8_0_ref: amax over the
// block; d = amax / 127 in FP32; id = d ? 1/d : 0; q = roundf(x * id) with the
// unrounded d; d stored through the FP32-to-FP16 round-to-nearest-even
// conversion.
inline constexpr std::size_t kQ8BlockValues = 32;
inline constexpr std::size_t kQ8BlockBytes = 34;

// Bytes of one row of `cols` values; cols % 32 == 0 is required (throws
// std::invalid_argument otherwise).
std::size_t Q8RowBytes(std::size_t cols);

// count is a multiple of 32; out holds count / 32 * 34 bytes.
void QuantizeQ8Rows(const float* x, std::size_t count, std::uint8_t* out);
// Little-endian BF16 input, widened exactly to FP32 first.
void QuantizeQ8RowsFromBf16(const std::uint16_t* x, std::size_t count, std::uint8_t* out);

// A whole row-major [rows][cols] BF16 matrix; out holds rows * Q8RowBytes(cols)
// bytes. Rows are independent, so the bytes do not depend on `threads`
// (0 or 1 run on the calling thread).
void QuantizeQ8MatrixFromBf16(const std::uint16_t* w, std::size_t rows, std::size_t cols,
                              std::uint8_t* out, unsigned threads);

// Inverse for tests: count (a multiple of 32) values from count / 32 blocks.
void DequantizeQ8Rows(const std::uint8_t* blocks, std::size_t count, float* out);

}  // namespace GUFOEXT_Q8_NS
