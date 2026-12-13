// Model configuration (host only; no GPU code).
#pragma once

#include <string>

namespace gufo::models::qwen3_reranker_8b {

struct ModelConfig {
  int layers{36};
  int hidden{4096};
  int heads{32};
  int kv_heads{8};
  int head_dim{128};
  int inter{12288};
  int vocab{151669};
  float eps{1e-6F};
  double rope_theta{1e6};
  bool tied{false};
};

// Reads <dir>/config.json. Returns false with *err when the file is absent or
// unreadable.
bool ReadModelConfig(const std::string& dir, ModelConfig* cfg,
                     std::string* err);
// True when the config is a shape this engine runs (today:
// Qwen3-Reranker-8B).
bool SupportedShape(const ModelConfig& cfg, std::string* why);

}  // namespace gufo::models::qwen3_reranker_8b
