// SPDX-License-Identifier: MIT
// Adapted from reax-gufo-extension ca57f02 (src/common/q8_quantize.cpp, MIT):
// namespace and include only, plus Q8RowBytes, QuantizeQ8MatrixFromBf16 and
// DequantizeQ8Rows below.
// GGUF Q8_0 quantization, byte-identical to ggml's quantize_row_q8_0_ref, the
// routine llama-quantize runs for Q8_0 (quantize_q8_0 ignores the importance
// matrix and calls the reference row quantizer). The half conversion of the
// block scale follows ggml_compute_fp32_to_fp16 (ggml-impl.h), the portable
// round-to-nearest-even conversion that F16C hardware also implements.
#include "q8_quantize.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__FAST_MATH__)
#error "q8_quantize.cpp needs IEEE arithmetic: Q8_0 bytes must equal ggml's"
#endif

namespace GUFOEXT_Q8_NS {
namespace {

static_assert(std::endian::native == std::endian::little,
              "GGUF and safetensors payloads are little-endian");

constexpr std::size_t kBlock = kQ8BlockValues;
constexpr std::size_t kBlockBytes = kQ8BlockBytes;

std::uint32_t Bits(float value) noexcept {
  return std::bit_cast<std::uint32_t>(value);
}
float FromBits(std::uint32_t bits) noexcept {
  return std::bit_cast<float>(bits);
}

// ggml_compute_fp32_to_fp16: round to nearest even, NaN to 0x7E00.
std::uint16_t Fp32ToFp16(float f) noexcept {
  const float scale_to_inf = FromBits(UINT32_C(0x77800000));
  const float scale_to_zero = FromBits(UINT32_C(0x08800000));
  float base = (std::fabs(f) * scale_to_inf) * scale_to_zero;
  const std::uint32_t w = Bits(f);
  const std::uint32_t shl1_w = w + w;
  const std::uint32_t sign = w & UINT32_C(0x80000000);
  std::uint32_t bias = shl1_w & UINT32_C(0xFF000000);
  if (bias < UINT32_C(0x71000000)) {
    bias = UINT32_C(0x71000000);
  }
  base = FromBits((bias >> 1) + UINT32_C(0x07800000)) + base;
  const std::uint32_t bits = Bits(base);
  const std::uint32_t exp_bits = (bits >> 13) & UINT32_C(0x00007C00);
  const std::uint32_t mantissa_bits = bits & UINT32_C(0x00000FFF);
  const std::uint32_t nonsign = exp_bits + mantissa_bits;
  return static_cast<std::uint16_t>(
      (sign >> 16) | (shl1_w > UINT32_C(0xFF000000) ? UINT32_C(0x7E00) : nonsign));
}

// Exact binary16 to binary32 (normals, subnormals, zero, inf, NaN).
float Fp16ToFp32(std::uint16_t h) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000U) << 16U;
  const std::uint32_t exponent = (h >> 10U) & 0x1FU;
  const std::uint32_t mantissa = h & 0x3FFU;
  if (exponent == 0) {
    const float magnitude = std::ldexp(static_cast<float>(mantissa), -24);
    return sign != 0 ? -magnitude : magnitude;
  }
  if (exponent == 31) {
    return FromBits(sign | 0x7F800000U | (mantissa << 13U));
  }
  return FromBits(sign | ((exponent + 112U) << 23U) | (mantissa << 13U));
}

// roundf (half away from zero) for |v| < 2^31. v - trunc(v) is exact for
// every float, so the comparison with one half decides like roundf does.
inline int RoundHalfAway(float v) noexcept {
  const int t = static_cast<int>(v);
  const float fraction = v - static_cast<float>(t);
  return t + static_cast<int>(fraction >= 0.5F) - static_cast<int>(fraction <= -0.5F);
}

inline void QuantizeBlock(const float* x, std::uint8_t* out) noexcept {
  float amax = 0.0F;
  for (std::size_t j = 0; j < kBlock; ++j) {
    const float v = std::fabs(x[j]);
    amax = amax > v ? amax : v;  // ggml MAX(amax, fabsf(v))
  }
  const float d = amax / 127.0F;  // ((1 << 7) - 1)
  const float id = d != 0.0F ? 1.0F / d : 0.0F;
  const std::uint16_t half = Fp32ToFp16(d);
  std::memcpy(out, &half, sizeof(half));
  for (std::size_t j = 0; j < kBlock; ++j) {
    const float x0 = x[j] * id;
    out[2 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(RoundHalfAway(x0)));
  }
}

}  // namespace

void QuantizeQ8Rows(const float* x, std::size_t count, std::uint8_t* out) {
  for (std::size_t block = 0; block < count / kBlock; ++block) {
    QuantizeBlock(x + block * kBlock, out + block * kBlockBytes);
  }
}

void QuantizeQ8RowsFromBf16(const std::uint16_t* x, std::size_t count, std::uint8_t* out) {
  float widened[kBlock];
  for (std::size_t block = 0; block < count / kBlock; ++block) {
    const std::uint16_t* source = x + block * kBlock;
    for (std::size_t j = 0; j < kBlock; ++j) {
      widened[j] = FromBits(static_cast<std::uint32_t>(source[j]) << 16U);
    }
    QuantizeBlock(widened, out + block * kBlockBytes);
  }
}

std::size_t Q8RowBytes(std::size_t cols) {
  if (cols % kBlock != 0) {
    throw std::invalid_argument("Q8_0 needs a column count that is a multiple of 32");
  }
  return cols / kBlock * kBlockBytes;
}

void QuantizeQ8MatrixFromBf16(const std::uint16_t* w, std::size_t rows, std::size_t cols,
                              std::uint8_t* out, unsigned threads) {
  const std::size_t row_bytes = Q8RowBytes(cols);
  const auto run = [&](std::size_t begin, std::size_t end) {
    for (std::size_t r = begin; r < end; ++r) {
      QuantizeQ8RowsFromBf16(w + r * cols, cols, out + r * row_bytes);
    }
  };
  const std::size_t workers = std::min<std::size_t>(threads, rows);
  if (workers <= 1) {
    run(0, rows);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(workers - 1);
  for (std::size_t t = 1; t < workers; ++t) {
    pool.emplace_back(run, rows * t / workers, rows * (t + 1) / workers);
  }
  run(0, rows / workers);
  for (auto& thread : pool) {
    thread.join();
  }
}

void DequantizeQ8Rows(const std::uint8_t* blocks, std::size_t count, float* out) {
  for (std::size_t block = 0; block < count / kBlock; ++block) {
    const std::uint8_t* in = blocks + block * kBlockBytes;
    std::uint16_t half = 0;
    std::memcpy(&half, in, sizeof(half));
    const float d = Fp16ToFp32(half);
    for (std::size_t j = 0; j < kBlock; ++j) {
      out[block * kBlock + j] = d * static_cast<float>(static_cast<std::int8_t>(in[2 + j]));
    }
  }
}

}  // namespace GUFOEXT_Q8_NS
