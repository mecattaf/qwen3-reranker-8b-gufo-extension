// CPU test: the probe claims the Qwen3-Reranker-8B checkpoint layout and
// nothing else, on synthetic directories (no weights are read).
#include "src/probe.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

using namespace gufo::models::qwen3_reranker_8b;

namespace fs = std::filesystem;
namespace {

int failures = 0;
void Expect(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok)
    ++failures;
}
void Write(const fs::path& p, const std::string& s) {
  fs::create_directories(p.parent_path());
  std::ofstream(p, std::ios::binary) << s;
}

const char* kConfig =
    R"({"architectures":["Qwen3ForCausalLM"],"head_dim":128,"hidden_size":4096,
"intermediate_size":12288,"num_attention_heads":32,"num_hidden_layers":36,"num_key_value_heads":8,
"rms_norm_eps":1e-06,"rope_theta":1000000,"tie_word_embeddings":false,"vocab_size":151669})";
const char* kConfig06b =
    R"({"architectures":["Qwen3ForCausalLM"],"head_dim":128,"hidden_size":1024,
"intermediate_size":3072,"num_attention_heads":16,"num_hidden_layers":28,"num_key_value_heads":8,
"rms_norm_eps":1e-06,"rope_theta":1000000,"tie_word_embeddings":true,"vocab_size":151669})";
const char* kIndex =
    R"({"metadata":{"total_size":16},"weight_map":{
"lm_head.weight":"model-00005-of-00005.safetensors",
"model.embed_tokens.weight":"model-00001-of-00005.safetensors",
"model.layers.0.mlp.up_proj.weight":"model-00001-of-00005.safetensors",
"model.layers.20.mlp.up_proj.weight":"model-00003-of-00005.safetensors",
"model.norm.weight":"model-00005-of-00005.safetensors"}})";
const char* kLogit = R"({"true_token_id": 9693, "false_token_id": 2152})";
const char* kTemplate =
    "<|im_start|>system\nJudge whether the Document meets the requirements "
    "based on the Query and the Instruct provided.";

struct Opts {
  std::string config = kConfig;
  bool index = true;
  bool single_file = false;
  std::string logit = kLogit;    // empty: no 1_LogitScore/config.json
  std::string tmpl = kTemplate;  // empty: no chat_template.jinja
  bool tokenizer = true;
  int shards_present = 3;  // of the three the index names; -1 none
  std::string readme_only_name;  // unused marker: names never matter
};

fs::path Make(const fs::path& base, const std::string& name, const Opts& o) {
  const fs::path d = base / name;
  fs::create_directories(d);
  Write(d / "config.json", o.config);
  if (o.index)
    Write(d / "model.safetensors.index.json", kIndex);
  if (o.single_file)
    Write(d / "model.safetensors", "x");
  const char* shards[] = {"model-00001-of-00005.safetensors",
                          "model-00003-of-00005.safetensors",
                          "model-00005-of-00005.safetensors"};
  for (int i = 0; i < o.shards_present; ++i)
    Write(d / shards[i], "x");
  if (!o.logit.empty())
    Write(d / "1_LogitScore" / "config.json", o.logit);
  if (!o.tmpl.empty())
    Write(d / "chat_template.jinja", o.tmpl);
  if (o.tokenizer)
    Write(d / "tokenizer.json", "{}");
  return d;
}

bool Probe(const fs::path& d) { return ProbeQwen3Reranker(d.string()); }

}  // namespace

int main() {
  const fs::path base =
      fs::temp_directory_path() /
      ("qwen3_reranker_8b_probe_test_" + std::to_string(std::rand()));
  fs::create_directories(base);
  std::string err;

  const auto good = Make(base, "model-a", {});
  Expect(Probe(good), "the 8B layout is claimed");
  Expect(ResolveQwen3Reranker(good.string(), &err),
         "the 8B layout resolves");

  Opts logit_only;
  logit_only.tmpl.clear();
  Expect(Probe(Make(base, "logit-only", logit_only)),
         "the 1_LogitScore marker alone is enough");
  Opts tmpl_only;
  tmpl_only.logit.clear();
  const auto t = Make(base, "template-only", tmpl_only);
  Expect(Probe(t), "the reranker chat template alone is enough");
  Expect(!ResolveQwen3Reranker(t.string(), &err) &&
             err.find("1_LogitScore") != std::string::npos,
         "but resolve reports the missing 1_LogitScore/config.json");

  Opts small;
  small.config = kConfig06b;
  small.index = false;
  small.single_file = true;
  const auto b06 = Make(base, "qwen3-reranker-0.6b", small);
  Expect(!Probe(b06), "a 0.6B reranker (any layout) is not claimed");
  Opts small_idx;
  small_idx.config = kConfig06b;
  Expect(!Probe(Make(base, "small-with-index", small_idx)),
         "a 0.6B config with an index is not claimed");
  Expect(!ResolveQwen3Reranker(b06.string(), &err) && !err.empty(),
         "resolve of a 0.6B directory reports an error");

  Opts single;
  single.index = false;
  single.single_file = true;
  Expect(!Probe(Make(base, "qwen3-reranker-8b-single", single)),
         "a directory with only model.safetensors is not claimed, whatever "
         "its name");

  Opts missing;
  missing.shards_present = 2;
  const auto ms = Make(base, "missing-shard", missing);
  Expect(Probe(ms), "a missing shard does not change the probe");
  Expect(!ResolveQwen3Reranker(ms.string(), &err) &&
             err.find("model-00005-of-00005.safetensors") != std::string::npos,
         "resolve names the missing shard");

  Opts wrong_ids;
  wrong_ids.logit = R"({"true_token_id": 9693, "false_token_id": 1234})";
  const auto wi = Make(base, "wrong-ids", wrong_ids);
  Expect(!ResolveQwen3Reranker(wi.string(), &err) &&
             err.find("2152") != std::string::npos,
         "resolve rejects wrong yes/no token ids");
  Opts no_ids;
  no_ids.logit = "{}";
  Expect(!ResolveQwen3Reranker(Make(base, "no-ids", no_ids).string(), &err),
         "resolve rejects a LogitScore config without token ids");

  Opts plain;
  plain.logit.clear();
  plain.tmpl = "<|im_start|>system\nYou are a helpful assistant.";
  Expect(!Probe(Make(base, "plain-qwen3-8b", plain)),
         "a non-reranker Qwen3 8B directory is not claimed");
  Opts plain_empty;
  plain_empty.logit.clear();
  plain_empty.tmpl.clear();
  Expect(!Probe(Make(base, "qwen3-reranker-8b-no-marker", plain_empty)),
         "no marker, no claim (directory names are not consulted)");

  Opts no_tok;
  no_tok.tokenizer = false;
  Expect(!ResolveQwen3Reranker(Make(base, "no-tokenizer", no_tok).string(),
                               &err) &&
             err.find("tokenizer.json") != std::string::npos,
         "resolve reports a missing tokenizer.json");

  std::string llama = kConfig;
  llama.replace(llama.find("Qwen3ForCausalLM"), 16, "LlamaForCausalLM");
  Opts other;
  other.config = llama;
  Expect(!Probe(Make(base, "llama", other)),
         "other architectures are not claimed");
  Expect(!Probe(base / "absent"), "a missing directory is not claimed");

  Opts bad_shard;
  const auto bs = Make(base, "bad-shard-name", bad_shard);
  Write(bs / "model.safetensors.index.json",
        R"({"weight_map":{"a":"../outside.safetensors"}})");
  Expect(!ResolveQwen3Reranker(bs.string(), &err) &&
             err.find("plain file name") != std::string::npos,
         "an index naming a path outside the directory is refused");

  if (const char* env = std::getenv("QWEN3_RERANKER_8B_MODEL");
      env != nullptr && env[0] != '\0') {
    Expect(ProbeQwen3Reranker(env), "the real model directory is claimed");
    Expect(ResolveQwen3Reranker(env, &err),
           "the real model directory resolves (all five shards present)");
  }

  fs::remove_all(base);
  std::printf("RESULT probe_test %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
