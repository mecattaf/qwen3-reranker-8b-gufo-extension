// Model configuration (host only; no GPU code).
#pragma once

#include <gufo/ext/options.hpp>
#include <string>
#include <string_view>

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

// Weight precision of the served model. BF16 runs the official safetensors as
// they are; Q8_0 quantizes the text-trunk linears to Q8_0 at load (src/q8).
enum class Weights { kBf16, kQ8 };

// Release switches, set by the rule in docs/QUALITY.md ("the default rule"):
//   kQ8Offered  false: the value q8_0 is refused with a plain error.
//   kQ8Default  the precision served when the option is not given.
// Release 0.2.0: on the device the Q8_0 form passed the relaxation G1r but not
// G1, so it is offered and opt-in; BF16 stays the default.
inline constexpr bool kQ8Offered = true;
inline constexpr bool kQ8Default = false;

// The provider option (declared in extension.json) and its two values.
inline constexpr std::string_view kWeightsOption =
    "--qwen3-reranker-8b-weights";
inline constexpr std::string_view kWeightsQ8 = "q8_0";
inline constexpr std::string_view kWeightsBf16 = "bf16";

// Precision from an explicit option value (null: not given, so `dflt`).
// Any other value is an error naming the two accepted ones; q8_0 is an error
// when `offered` is false.
bool ResolveWeights(const std::string* value, bool offered, bool dflt,
                    Weights* out, std::string* err);
// The same with the release constants, from the explicit provider options.
bool WeightsFromOptions(const gufo::ext::ParsedOptions& options, Weights* out,
                        std::string* err);
// The model id a client sees for a precision.
const char* ModelIdFor(Weights weights);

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
