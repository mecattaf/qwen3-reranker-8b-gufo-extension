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
// True when the config is the shape this extension ships (Qwen3-Reranker-8B:
// the numbers of src/hip/shape.hpp in the default build).
bool SupportedShape(const ModelConfig& cfg, std::string* why);

// The yes/no token ids of <dir>/1_LogitScore/config.json (true_token_id,
// false_token_id). Without the file: *present = false and the ids are left as
// they are. Returns false with *err when the file exists but cannot be read or
// lacks the two ids.
bool ReadLogitScoreIds(const std::string& dir, int* yes_id, int* no_id,
                       bool* present, std::string* err);

}  // namespace gufo::models::qwen3_reranker_8b
