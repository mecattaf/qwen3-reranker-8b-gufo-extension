// SPDX-License-Identifier: MIT
// Qwen3-Reranker-8B on Q8_0 weights made at load from the official BF16
// safetensors, beside the BF16 engine (src/engine.hpp), which it does not
// touch. Not part of the shared src/q8 set (src/q8/README.md).
//
// Port of the Qwen3-Embedding-8B extension's encoder runtime (v0.2.0 0b2f6e0,
// src/hip/encoder_runtime.{hpp,cpp}, MIT) to this checkpoint and this output:
//   - weights: WeightsIndex and q8engine::WeightLoader instead of a GGUF; the
//     seven trunk linears of every layer are quantized to Q8_0 at load and
//     uploaded one tensor at a time; the embedding table stays BF16; norms are
//     widened to FP32; no head matrix on the device;
//   - forward: the donor's packed causal forward with exact activations (FP32
//     split into two FP16 planes, exact Q8 codes, FP32 accumulation); the
//     donor's llama.cpp q8_1 activation rounding is not carried over;
//   - output: the last row of every sequence after the final norm, in FP32,
//     not L2-normalized; the yes/no head runs on the host in FP32 from the two
//     lm_head.weight rows the BF16 engine reads: margin = l_yes - l_no.
// No shared prefix and no last-layer trim (BF16-engine optimisations).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "src/config.hpp"
#include "src/engine.hpp"  // PairScore, Status
#include "src/prompt.hpp"  // kMaxPairTokens

namespace gufo::models::qwen3_reranker_8b {

// The longest pair the Q8 engine scores: the runner's per-pair limit, capped
// at 8,192 tokens.
inline constexpr int kQ8MaxPairTokens =
    kMaxPairTokens < 8192 ? kMaxPairTokens : 8192;
// Scratch holds a device batch of max(kQ8MinBatchTokens, max_pair_tokens)
// tokens.
inline constexpr int kQ8MinBatchTokens = 4096;

struct Q8EngineOptions {
  // Longest pair accepted (clamped to 1..kQ8MaxPairTokens).
  int max_pair_tokens{kQ8MaxPairTokens};
  // Quantizer threads (clamped to 1..8).
  unsigned quantize_threads{8};
  // Bisecting only: run the first `layers` layers, then the final norm and
  // the head (0 = every layer). Never set by the runner.
  int layers{0};
};

// What Create did, for the load log and the reports.
struct Q8LoadReport {
  double open_seconds{0};      // config, index, shard headers, refusals,
                               // head rows
  double read_seconds{0};      // BF16 tensor bytes read from the checkpoint
  double quantize_seconds{0};  // QuantizeQ8MatrixFromBf16
  double upload_seconds{0};    // device allocation and copies of the weights
  double scratch_seconds{0};   // scratch allocation
  double warmup_seconds{0};    // one forward per projection path
  double total_seconds{0};
  std::size_t weight_bytes{0};   // device bytes of the weights
  std::size_t scratch_bytes{0};  // device bytes of the scratch
  std::size_t attention_scratch_bytes{0};  // part of scratch_bytes
  std::size_t batch_tokens{0};   // rows the scratch holds
  unsigned quantize_threads{0};
  bool managed_fallback{false};  // some allocation fell back to managed memory
};

class Q8Engine {
public:
  // Loads, quantizes and uploads the weights of the Qwen3-Reranker-8B
  // directory, allocates the scratch and warms every kernel up. Null with
  // *err when the directory is not this model (shape, yes/no ids, any tensor
  // not BF16, a missing tensor or one of an unexpected shape: all checked
  // before the first upload), the weights do not fit or the device is
  // unusable.
  static std::unique_ptr<Q8Engine> Create(const std::string& model_dir,
                                          const Q8EngineOptions& opts,
                                          std::string* err);
  ~Q8Engine();
  Q8Engine(const Q8Engine&) = delete;
  Q8Engine& operator=(const Q8Engine&) = delete;

  // Scores each full token sequence (prompt prefix + body + suffix, run
  // exactly as given; the score is read at the last token). Sequences are
  // packed in order into device batches of at most batch_tokens() tokens.
  // `cancelled` is polled before each batch and between layers. kInvalid for
  // an empty sequence, a token id outside the vocabulary or a sequence longer
  // than max_pair_tokens(); kDeviceLost once the device is unusable.
  // `shared_prefix` is accepted so a caller can drive either engine the same
  // way, and ignored: every pair runs in full.
  Status Score(const std::vector<std::vector<std::int32_t>>& seqs,
               const std::function<bool()>& cancelled,
               std::vector<PairScore>* out, std::string* err,
               std::size_t shared_prefix = 0);

  // Always 0: the Q8 engine has no shared-prefix path, so a caller that
  // compares this with its prefix length declares none.
  [[nodiscard]] std::size_t Boundary(
      const std::vector<std::int32_t>& ids) const;

  // Tokens per device batch, 1..capacity (capacity = the scratch rows). One
  // token runs every pair alone. Tests and the bench only.
  void SetBatchTokens(int tokens);
  [[nodiscard]] int batch_tokens() const;
  [[nodiscard]] int max_pair_tokens() const;

  [[nodiscard]] const ModelConfig& config() const;
  [[nodiscard]] const Q8EngineOptions& options() const;
  [[nodiscard]] const Q8LoadReport& load_report() const;
  // Weights plus scratch (all allocated by Create).
  [[nodiscard]] std::size_t DeviceBytes() const;
  [[nodiscard]] std::size_t WeightBytes() const;
  [[nodiscard]] bool device_lost() const;

private:
  struct Impl;
  explicit Q8Engine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen3_reranker_8b
