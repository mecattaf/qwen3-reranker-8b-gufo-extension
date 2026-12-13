// CPU test: ReadModelConfig and SupportedShape accept Qwen3-Reranker-8B and
// nothing else. Synthetic config.json files; with QWEN3_RERANKER_8B_MODEL set
// the real model's config.json is checked too (exit 77 never: the synthetic
// checks always run).
#include "src/config.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

using namespace gufo::models::qwen3_reranker_8b;
namespace fs = std::filesystem;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

std::string Config(int layers, int hidden, int heads, int kv, int head_dim,
                   int inter, int vocab, bool tied) {
  return "{\"architectures\":[\"Qwen3ForCausalLM\"],\"num_hidden_layers\":" +
         std::to_string(layers) + ",\"hidden_size\":" + std::to_string(hidden) +
         ",\"num_attention_heads\":" + std::to_string(heads) +
         ",\"num_key_value_heads\":" + std::to_string(kv) +
         ",\"head_dim\":" + std::to_string(head_dim) +
         ",\"intermediate_size\":" + std::to_string(inter) +
         ",\"vocab_size\":" + std::to_string(vocab) +
         ",\"rms_norm_eps\":1e-06,\"rope_theta\":1000000,"
         "\"tie_word_embeddings\":" +
         (tied ? "true" : "false") + "}";
}

bool Load(const fs::path& dir, const std::string& text, ModelConfig* cfg,
          std::string* err) {
  fs::create_directories(dir);
  std::ofstream(dir / "config.json", std::ios::binary) << text;
  return ReadModelConfig(dir.string(), cfg, err);
}

}  // namespace

int main() {
  const fs::path base = fs::temp_directory_path() /
                        ("qwen3_reranker_8b_config_test_" +
                         std::to_string(std::rand()));
  std::string err;

  ModelConfig c;
  Expect(Load(base / "ok", Config(36, 4096, 32, 8, 128, 12288, 151669, false),
              &c, &err),
         "the 8B config.json reads");
  Expect(c.layers == 36 && c.hidden == 4096 && c.heads == 32 &&
             c.kv_heads == 8 && c.head_dim == 128 && c.inter == 12288 &&
             c.vocab == 151669 && !c.tied,
         "the fields are read");
  Expect(SupportedShape(c, &err), "the 8B shape is supported");

  struct Case {
    const char* name;
    std::string text;
  };
  const Case bad[] = {
      {"0.6B (28 x 1024, 16 heads, tied)",
       Config(28, 1024, 16, 8, 128, 3072, 151669, true)},
      {"4B (36 x 2560)", Config(36, 2560, 32, 8, 128, 9728, 151669, true)},
      {"8B but tied embeddings",
       Config(36, 4096, 32, 8, 128, 12288, 151669, true)},
      {"8B with 35 layers",
       Config(35, 4096, 32, 8, 128, 12288, 151669, false)},
      {"8B with 16 kv heads",
       Config(36, 4096, 32, 16, 128, 12288, 151669, false)},
      {"8B with another intermediate size",
       Config(36, 4096, 32, 8, 128, 11008, 151669, false)},
      {"8B with another vocabulary",
       Config(36, 4096, 32, 8, 128, 12288, 151936, false)},
      {"8B with head_dim 64",
       Config(36, 4096, 32, 8, 64, 12288, 151669, false)},
  };
  int i = 0;
  for (const Case& b : bad) {
    ModelConfig x;
    const bool read = Load(base / ("bad" + std::to_string(i++)), b.text, &x, &err);
    err.clear();
    const bool supported = read && SupportedShape(x, &err);
    Expect(read && !supported, std::string("rejected: ") + b.name);
    Expect(supported || err.find("Qwen3-Reranker-8B only") != std::string::npos,
          std::string("the message names the 8B build: ") + b.name);
  }

  ModelConfig d;
  Expect(!SupportedShape(ModelConfig{.layers = 28}, nullptr),
         "SupportedShape accepts a null message pointer");
  Expect(SupportedShape(d, nullptr), "the defaults are the 8B shape");

  ModelConfig none;
  Expect(!ReadModelConfig((base / "absent").string(), &none, &err) &&
             err.find("config.json") != std::string::npos,
         "a missing config.json is an error");
  Expect(!Load(base / "garbage", "{not json", &none, &err) && !err.empty(),
         "an unparsable config.json is an error");

  if (const char* env = std::getenv("QWEN3_RERANKER_8B_MODEL");
      env != nullptr && env[0] != '\0') {
    ModelConfig real;
    Expect(ReadModelConfig(env, &real, &err) && SupportedShape(real, &err),
           "the model directory's config.json is the supported shape");
  }

  fs::remove_all(base);
  std::printf("RESULT config_test %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
