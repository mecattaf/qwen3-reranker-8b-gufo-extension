// SPDX-License-Identifier: MIT
// engine_q8_weights.hpp: the host side of the reranker's Q8_0 engine
// (src/q8/engine_q8.hpp): which tensors go to the device, in which form, and
// the bytes each one is uploaded as. Host only (no GPU code), so the CPU test
// tests/q8_weights_test.cpp runs every line the engine runs before its copies.
//
// Not part of the shared src/q8 set (src/q8/README.md): it reads the
// reranker's WeightsIndex and lives in the reranker's own namespace.
//
// Forms on the device:
//   - the seven text-trunk linears of every layer (q, k, v, o, gate, up,
//     down): GGUF Q8_0 blocks made from the BF16 rows by
//     QuantizeQ8MatrixFromBf16 (rows are output rows, blocks run along the
//     input width);
//   - model.embed_tokens.weight: the BF16 bytes as stored (a lookup; the
//     Embedding kernel reads BF16);
//   - every norm vector: BF16 widened exactly to FP32;
//   - lm_head.weight: not uploaded. Its two yes/no rows are widened to FP32
//     on the host (HeadRows) and the head runs there.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/config.hpp"
#include "src/weights_index.hpp"

namespace gufo::models::qwen3_reranker_8b::q8engine {

// How a tensor is held on the device.
enum class DeviceType { kQ8_0, kBF16, kF32 };
[[nodiscard]] const char* Name(DeviceType type);

enum class Role {
  kEmbed,
  kFinalNorm,
  kInputNorm,
  kQ,
  kK,
  kV,
  kQNorm,
  kKNorm,
  kO,
  kPostNorm,
  kGate,
  kUp,
  kDown,
};

struct TensorSpec {
  std::string name;  // checkpoint tensor name
  Role role{Role::kEmbed};
  int layer{-1};     // -1 for the model-level tensors
  DeviceType type{DeviceType::kF32};
  std::uint32_t rows{1};  // output rows of a matrix; 1 for a vector
  std::uint32_t cols{0};  // input width of a matrix; length of a vector
};

// The tensors the engine puts on the device, in load order: the embedding,
// the final norm, then per layer the input norm, q, k, v, q_norm, k_norm, o,
// the post-attention norm, gate, up and down.
[[nodiscard]] std::vector<TensorSpec> LoadPlan(const ModelConfig& cfg);

// Device bytes of one tensor of the plan, and of the whole plan.
[[nodiscard]] std::size_t DeviceBytes(const TensorSpec& spec);
[[nodiscard]] std::size_t WeightBytes(const ModelConfig& cfg);

// The first reason the checkpoint cannot be loaded, empty when none: a tensor
// of the checkpoint that is not BF16 (any tensor, as the BF16 engine refuses
// it), a missing tensor or one of an unexpected shape (CheckTensors), or an
// input width that Q8_0 blocks of 32 cannot tile. Run before any upload.
[[nodiscard]] std::string CheckCheckpoint(const WeightsIndex& index,
                                          const ModelConfig& cfg);

// One tensor as it is copied to the device.
struct HostTensor {
  DeviceType type{DeviceType::kF32};
  std::uint32_t rows{0}, cols{0};
  std::vector<char> bytes;
};

class WeightLoader {
public:
  // Opens the checkpoint's index and shard headers (WeightsIndex) and applies
  // CheckCheckpoint. Throws std::runtime_error naming the problem. `threads`
  // is the quantizer's thread count, clamped to 1..8.
  WeightLoader(const std::string& dir, const ModelConfig& cfg,
               unsigned threads);
  WeightLoader(const WeightLoader&) = delete;
  WeightLoader& operator=(const WeightLoader&) = delete;
  ~WeightLoader();

  [[nodiscard]] const std::vector<TensorSpec>& plan() const { return plan_; }
  [[nodiscard]] unsigned threads() const { return threads_; }

  // The bytes of one tensor of plan() in its device form. One tensor at a
  // time: `out` and an internal staging buffer are the only host copies.
  void Load(const TensorSpec& spec, HostTensor* out);

  // Rows `yes` and `no` of lm_head.weight (of the embedding when the config
  // ties them), widened exactly to FP32.
  void HeadRows(int yes, int no, std::vector<float>* yes_row,
                std::vector<float>* no_row);

  // Seconds spent reading tensor bytes and quantizing, since construction.
  [[nodiscard]] double read_seconds() const { return read_seconds_; }
  [[nodiscard]] double quantize_seconds() const { return quantize_seconds_; }

private:
  ModelConfig cfg_;
  std::unique_ptr<WeightsIndex> index_;
  std::unique_ptr<TensorReader> reader_;
  std::vector<TensorSpec> plan_;
  std::vector<char> staging_;
  unsigned threads_{1};
  double read_seconds_{0};
  double quantize_seconds_{0};
};

// Greedy device batches of whole sequences, in order: a batch takes the next
// sequence while the batch's tokens stay within `budget`; a batch always
// takes at least one sequence. Returns the end index of every batch.
[[nodiscard]] std::vector<std::size_t> PackBatches(
    const std::vector<std::size_t>& lengths, std::size_t budget);

}  // namespace gufo::models::qwen3_reranker_8b::q8engine
