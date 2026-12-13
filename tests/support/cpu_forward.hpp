// cpu_forward.hpp: an fp32 CPU forward of a Qwen3 reranker checkpoint, for
// tests and bisecting only (never shipped, never fast).
//
// It reads the weights through the engine's own WeightsIndex / TensorReader
// and, in the engine layout, through the engine's own head split
// (head_split::StackQkv, PermuteColumnBlocks): one GEMM per 16-head pass over
// the stacked qkv rows, 16-over-8 attention passes (local head j reads kv head
// j / 2) and the O projection over permuted columns, then the yes/no rows of
// lm_head.weight (untied) or of the embedding (tied). With engine_layout false
// it runs the model's own grouping instead (head h reads kv head h / G).
// Everything is fp32 with fp32 dot products in a fixed order; the comparison
// against the transformers FP32 reference therefore tests the loader, the
// layout and the head, not the GPU's precision.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "src/config.hpp"

namespace gufo::models::qwen3_reranker_8b::cpuref {

struct CpuForwardOptions {
  int layers{0};               // 0: every layer; N: the first N, then the head
  int threads{8};
  bool engine_layout{true};
  int yes_id{9693}, no_id{2152};
};

struct CpuPairResult {
  double margin{0}, l_yes{0}, l_no{0};
  std::vector<float> hidden;  // the final-normed last row (hidden size)
};

// Throws std::runtime_error on a weights problem.
std::vector<CpuPairResult> CpuForward(
    const std::string& model_dir, const ModelConfig& cfg,
    const std::vector<std::vector<std::int32_t>>& seqs,
    const CpuForwardOptions& opts);

}  // namespace gufo::models::qwen3_reranker_8b::cpuref
