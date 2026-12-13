// From the Qwen3-Embedding-8B extension (src/weights.hpp, MIT, v0.2.0 0b2f6e0):
// the Tensor struct only.
#pragma once
#include <cstddef>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>

#include "q8_namespace.hpp"

namespace GUFOEXT_Q8_NS {

namespace core = gufo::core;

/// One weight: `data` points at its encoded bytes (host memory, or a device
/// buffer after upload). `cols` is the input width of a matrix, `rows` the
/// number of output rows (1 for vectors). For Q8_0, `cols` is a multiple of
/// 32 and `bytes` is rows * cols / 32 * 34.
struct Tensor {
  const void* data{};
  core::GgmlType type{};
  std::uint32_t cols{}, rows{};
  std::size_t bytes{};
};

}  // namespace GUFOEXT_Q8_NS
