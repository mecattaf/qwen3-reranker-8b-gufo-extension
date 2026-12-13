// SPDX-License-Identifier: MIT
// CPU test of the Q8_0 at-load quantizer (src/q8/q8_quantize.*) against the
// fixture written by tools/reference/make_q8_fixture.py (ggml layout).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/q8/q8_quantize.hpp"

namespace q = GUFOEXT_Q8_NS;

#ifndef QWEN3_RERANKER_8B_FIXTURE_DIR
#error "QWEN3_RERANKER_8B_FIXTURE_DIR must name tests/fixtures"
#endif

namespace {

int failures = 0;

void Expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) {
    ++failures;
  }
}

template <typename T>
std::vector<T> ReadFile(const std::string& name) {
  std::ifstream in(std::string(QWEN3_RERANKER_8B_FIXTURE_DIR) + "/q8/" + name, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot open fixture " + name);
  }
  std::vector<char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::vector<T> out(raw.size() / sizeof(T));
  std::memcpy(out.data(), raw.data(), out.size() * sizeof(T));
  return out;
}

float Widen(std::uint16_t bits) { return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U); }

// binary16 to float for the normal and subnormal range the tests meet.
float Half(std::uint16_t h) {
  const int exponent = (h >> 10) & 0x1F;
  const int mantissa = h & 0x3FF;
  const float magnitude =
      exponent == 0 ? std::ldexp(float(mantissa), -24) : std::ldexp(float(mantissa | 0x400), exponent - 25);
  return (h & 0x8000) != 0 ? -magnitude : magnitude;
}

}  // namespace

int main() try {
  const auto values = ReadFile<float>("values.f32");
  const auto bf16 = ReadFile<std::uint16_t>("values.bf16");
  const auto expected = ReadFile<std::uint8_t>("blocks.q8");
  const std::size_t n = values.size();
  Expect(n == 8192 && bf16.size() == n && expected.size() == n / 32 * 34, "fixture sizes");

  // Fixture bytes.
  std::vector<std::uint8_t> got(expected.size());
  q::QuantizeQ8Rows(values.data(), n, got.data());
  Expect(got == expected, "QuantizeQ8Rows equals the fixture (ggml layout)");

  // BF16 entry equals widen-then-quantize.
  std::vector<float> widened(n);
  for (std::size_t i = 0; i < n; ++i) {
    widened[i] = Widen(bf16[i]);
  }
  std::vector<std::uint8_t> from_widened(expected.size()), from_bf16(expected.size());
  q::QuantizeQ8Rows(widened.data(), n, from_widened.data());
  q::QuantizeQ8RowsFromBf16(bf16.data(), n, from_bf16.data());
  Expect(from_bf16 == from_widened, "QuantizeQ8RowsFromBf16 equals widen-then-quantize");

  // Block layout: 34 bytes, FP16 d first, then 32 int8.
  Expect(q::Q8RowBytes(4096) == 4096 / 32 * 34, "Q8RowBytes(4096)");
  bool threw = false;
  try {
    (void)q::Q8RowBytes(100);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Expect(threw, "Q8RowBytes refuses cols % 32 != 0");
  bool layout = true;
  for (std::size_t b = 0; b < n / 32; ++b) {
    float amax = 0;
    for (std::size_t j = 0; j < 32; ++j) {
      amax = std::max(amax, std::fabs(values[b * 32 + j]));
    }
    std::uint16_t half;
    std::memcpy(&half, &got[b * 34], 2);
    const float d = Half(half);
    const float want = amax / 127.0F;
    // binary16 rounding: relative 2^-11 for normals, absolute 2^-25 below.
    layout = layout && std::fabs(d - want) <= std::max(want * 4.9e-4F, 3.0e-8F);
  }
  Expect(layout, "block = binary16 d (amax / 127) then 32 int8 values, 34 bytes");

  // Threads: whole matrix, rows independent. 37 rows x 4096 columns drawn
  // from the fixture values so that every thread count splits differently.
  const std::size_t rows = 37, cols = 4096;
  std::mt19937 rng(7);
  std::vector<std::uint16_t> matrix(rows * cols);
  for (auto& v : matrix) {
    v = bf16[rng() % n];
  }
  const std::size_t row_bytes = q::Q8RowBytes(cols);
  std::vector<std::uint8_t> serial(rows * row_bytes), t1(serial.size()), t3(serial.size()), t8(serial.size());
  for (std::size_t r = 0; r < rows; ++r) {
    q::QuantizeQ8RowsFromBf16(matrix.data() + r * cols, cols, serial.data() + r * row_bytes);
  }
  q::QuantizeQ8MatrixFromBf16(matrix.data(), rows, cols, t1.data(), 1);
  q::QuantizeQ8MatrixFromBf16(matrix.data(), rows, cols, t3.data(), 3);
  q::QuantizeQ8MatrixFromBf16(matrix.data(), rows, cols, t8.data(), 8);
  Expect(t1 == serial, "1 thread equals row by row");
  Expect(t3 == t1 && t8 == t1, "1, 3 and 8 threads give identical bytes");
  std::vector<std::uint8_t> few(row_bytes * 2), few_ref(row_bytes * 2);
  q::QuantizeQ8MatrixFromBf16(matrix.data(), 2, cols, few.data(), 8);
  std::copy(serial.begin(), serial.begin() + few_ref.size(), few_ref.begin());
  Expect(few == few_ref, "more threads than rows");

  // Dequantize round trip: |x - deq| within half a step plus the binary16
  // error of d on the largest codes.
  std::vector<float> back(n);
  q::DequantizeQ8Rows(got.data(), n, back.data());
  bool within = true;
  double worst = 0;
  for (std::size_t b = 0; b < n / 32; ++b) {
    std::uint16_t half;
    std::memcpy(&half, &got[b * 34], 2);
    const double d = Half(half);
    float amax = 0;
    for (std::size_t j = 0; j < 32; ++j) {
      amax = std::max(amax, std::fabs(values[b * 32 + j]));
    }
    // Rounding of x/d (half a step) plus the binary16 error of d times the
    // code (relative 2^-11 for normals, absolute 2^-25 for subnormals).
    const double d_true = amax / 127.0;
    const double bound = d_true * 0.5 + 127 * std::max(d_true * 4.9e-4, 3.0e-8) + 1e-12;
    for (std::size_t j = 0; j < 32; ++j) {
      const double e = std::fabs(double(values[b * 32 + j]) - back[b * 32 + j]);
      worst = std::max(worst, d > 0 ? e / bound : 0.0);
      // Blocks whose scale underflows in binary16 dequantize to zero.
      within = within && (d == 0 ? back[b * 32 + j] == 0.0F : e <= bound);
    }
  }
  Expect(within, "dequantize round trip within half a step (worst " + std::to_string(worst) + " of bound)");
  std::printf("q8_quantize_test: %s\n", failures == 0 ? "all checks passed" : "FAILED");
  return failures == 0 ? 0 : 1;
} catch (const std::exception& e) {
  std::printf("FAIL q8_quantize_test: %s\n", e.what());
  return 1;
}
