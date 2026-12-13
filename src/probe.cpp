#include "src/probe.hpp"

#include <exception>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <set>
#include <sstream>

#include "src/config.hpp"

namespace gufo::models::qwen3_reranker_8b {
namespace {

namespace fs = std::filesystem;

constexpr char kRerankerMarker[] =
    "Judge whether the Document meets the requirements";
constexpr int kTrueTokenId = 9693;   // "yes"
constexpr int kFalseTokenId = 2152;  // "no"

bool Slurp(const fs::path& p, std::string* out, std::size_t limit = 8 << 20) {
  std::ifstream f(p, std::ios::binary);
  if (!f)
    return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  *out = ss.str();
  return out->size() <= limit;
}

bool IsRegularFile(const fs::path& p) {
  std::error_code ec;
  return fs::is_regular_file(p, ec);
}

bool LooksLikeReranker(const fs::path& root) {
  std::string t;
  if (Slurp(root / "chat_template.jinja", &t) &&
      t.find(kRerankerMarker) != std::string::npos)
    return true;
  return IsRegularFile(root / "1_LogitScore" / "config.json");
}

bool IsQwen3Causal(const json::Value& v) {
  const json::Value* arch = v.find("architectures");
  if (arch == nullptr || !arch->is_array())
    return false;
  for (const auto& a : arch->items()) {
    if (a.is_string() && a.str() == "Qwen3ForCausalLM")
      return true;
  }
  return false;
}

// The distinct shard files named by the index's weight_map, in sorted order.
bool ReadShardNames(const fs::path& index, std::set<std::string>* shards,
                    std::string* error) {
  std::string text;
  if (!Slurp(index, &text)) {
    *error = "cannot read " + index.string();
    return false;
  }
  try {
    const json::Value v = json::parse(text);
    const json::Value* map = v.find("weight_map");
    if (map == nullptr || !map->is_object() || map->members().empty()) {
      *error = index.string() + " has no weight_map";
      return false;
    }
    for (const auto& kv : map->members()) {
      if (!kv.second.is_string() || kv.second.str().empty()) {
        *error = index.string() + ": tensor " + kv.first +
                 " does not name a shard file";
        return false;
      }
      const std::string& name = kv.second.str();
      if (name.find('/') != std::string::npos ||
          name.find('\\') != std::string::npos || name == "." ||
          name == "..") {
        *error = index.string() + ": shard name '" + name +
                 "' is not a plain file name";
        return false;
      }
      shards->insert(name);
    }
  } catch (const std::exception& e) {
    *error = index.string() + ": " + e.what();
    return false;
  }
  return true;
}

}  // namespace

bool ProbeQwen3Reranker(std::string_view model_root) {
  try {
    const fs::path root{std::string(model_root)};
    std::string cfg_text;
    if (!Slurp(root / "config.json", &cfg_text))
      return false;
    if (!IsQwen3Causal(json::parse(cfg_text)))
      return false;
    ModelConfig cfg;
    std::string err;
    if (!ReadModelConfig(std::string(model_root), &cfg, &err) ||
        !SupportedShape(cfg, nullptr))
      return false;
    if (!IsRegularFile(root / "model.safetensors.index.json"))
      return false;
    return LooksLikeReranker(root);
  } catch (const std::exception&) {
    return false;
  }
}

bool ResolveQwen3Reranker(std::string_view model_root, std::string* error) {
  const fs::path root{std::string(model_root)};
  auto fail = [&](const std::string& m) {
    if (error != nullptr)
      *error = m;
    return false;
  };
  for (const char* f :
       {"config.json", "tokenizer.json", "model.safetensors.index.json"}) {
    if (!IsRegularFile(root / f))
      return fail(std::string("missing ") + f + " in " +
                  std::string(model_root));
  }
  ModelConfig cfg;
  std::string err;
  if (!ReadModelConfig(std::string(model_root), &cfg, &err))
    return fail(err);
  if (!SupportedShape(cfg, &err))
    return fail(err);

  std::set<std::string> shards;
  if (!ReadShardNames(root / "model.safetensors.index.json", &shards, &err))
    return fail(err);
  for (const std::string& s : shards) {
    if (!IsRegularFile(root / s))
      return fail("missing weight shard " + s + " named by " +
                  "model.safetensors.index.json in " +
                  std::string(model_root));
  }

  const fs::path logit = root / "1_LogitScore" / "config.json";
  std::string text;
  if (!Slurp(logit, &text))
    return fail("missing 1_LogitScore/config.json in " +
                std::string(model_root));
  try {
    const json::Value v = json::parse(text);
    const json::Value* t = v.find("true_token_id");
    const json::Value* f = v.find("false_token_id");
    if (t == nullptr || !t->is_number() || f == nullptr || !f->is_number())
      return fail("1_LogitScore/config.json lacks true_token_id or "
                  "false_token_id");
    if (static_cast<int>(t->as_double()) != kTrueTokenId ||
        static_cast<int>(f->as_double()) != kFalseTokenId)
      return fail("1_LogitScore/config.json: expected true_token_id 9693 and "
                  "false_token_id 2152");
  } catch (const std::exception& e) {
    return fail(std::string("1_LogitScore/config.json: ") + e.what());
  }
  return true;
}

}  // namespace gufo::models::qwen3_reranker_8b
