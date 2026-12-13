#include "src/config.hpp"

#include <exception>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>

#include "src/hip/shape.hpp"

namespace gufo::models::qwen3_reranker_8b {
namespace {

bool ReadFile(const std::string& path, std::string* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  *out = ss.str();
  return true;
}

}  // namespace

bool ResolveWeights(const std::string* value, bool offered, bool dflt,
                    Weights* out, std::string* err) {
  if (value == nullptr) {
    *out = (dflt && offered) ? Weights::kQ8 : Weights::kBf16;
    return true;
  }
  if (*value == kWeightsBf16) {
    *out = Weights::kBf16;
    return true;
  }
  if (*value == kWeightsQ8) {
    if (!offered) {
      if (err)
        *err = std::string(kWeightsOption) +
               ": q8_0 is not available in this release; use bf16";
      return false;
    }
    *out = Weights::kQ8;
    return true;
  }
  if (err)
    *err = std::string(kWeightsOption) + " must be q8_0 or bf16, not \"" +
           *value + "\"";
  return false;
}

bool WeightsFromOptions(const gufo::ext::ParsedOptions& options, Weights* out,
                        std::string* err) {
  const std::string* value =
      gufo::ext::FindOption<std::string>(options, kWeightsOption);
  return ResolveWeights(value, kQ8Offered, kQ8Default, out, err);
}

const char* ModelIdFor(Weights weights) {
  return weights == Weights::kQ8 ? "qwen3-reranker-8b-q8" : "qwen3-reranker-8b";
}

bool ReadModelConfig(const std::string& dir, ModelConfig* cfg,
                     std::string* err) {
  std::string text;
  if (!ReadFile(dir + "/config.json", &text)) {
    if (err)
      *err = "cannot read " + dir + "/config.json";
    return false;
  }
  try {
    const json::Value v = json::parse(text);
    auto num = [&](const char* key, double dflt) {
      const json::Value* f = v.find(key);
      return (f != nullptr && f->is_number()) ? f->as_double() : dflt;
    };
    cfg->layers = static_cast<int>(num("num_hidden_layers", 0));
    cfg->hidden = static_cast<int>(num("hidden_size", 0));
    cfg->heads = static_cast<int>(num("num_attention_heads", 0));
    cfg->kv_heads = static_cast<int>(num("num_key_value_heads", 0));
    cfg->head_dim = static_cast<int>(num("head_dim", 0));
    cfg->inter = static_cast<int>(num("intermediate_size", 0));
    cfg->vocab = static_cast<int>(num("vocab_size", 0));
    cfg->eps = static_cast<float>(num("rms_norm_eps", 1e-6));
    cfg->rope_theta = num("rope_theta", 1e6);
    const json::Value* tie = v.find("tie_word_embeddings");
    cfg->tied = tie != nullptr && tie->is_bool() ? tie->as_bool() : true;
  } catch (const std::exception& e) {
    if (err)
      *err = std::string("config.json: ") + e.what();
    return false;
  }
  return true;
}

bool SupportedShape(const ModelConfig& c, std::string* why) {
  // lm_head.weight is a separate tensor (untied); its rows 9693 and 2152 are
  // the yes/no readout.
  const bool ok = c.layers == shape::kLayers && c.hidden == shape::kHidden &&
                  c.heads == shape::kHeads && c.kv_heads == shape::kKvHeads &&
                  c.head_dim == shape::kHeadDim && c.inter == shape::kInter &&
                  c.vocab == shape::kVocab && c.tied == shape::kTiedHead;
  if (!ok && why)
    *why = std::string("unsupported model shape (this build runs ") +
           shape::kModelName + " only)";
  return ok;
}

bool ReadLogitScoreIds(const std::string& dir, int* yes_id, int* no_id,
                       bool* present, std::string* err) {
  const std::string path = dir + "/1_LogitScore/config.json";
  std::error_code ec;
  *present = std::filesystem::is_regular_file(path, ec);
  if (!*present)
    return true;
  std::string text;
  if (!ReadFile(path, &text)) {
    if (err)
      *err = "cannot read " + path;
    return false;
  }
  try {
    const json::Value v = json::parse(text);
    const json::Value* t = v.find("true_token_id");
    const json::Value* f = v.find("false_token_id");
    if (t == nullptr || !t->is_number() || f == nullptr || !f->is_number()) {
      if (err)
        *err = path + " lacks true_token_id or false_token_id";
      return false;
    }
    *yes_id = static_cast<int>(t->as_double());
    *no_id = static_cast<int>(f->as_double());
  } catch (const std::exception& e) {
    if (err)
      *err = path + ": " + e.what();
    return false;
  }
  return true;
}

}  // namespace gufo::models::qwen3_reranker_8b
