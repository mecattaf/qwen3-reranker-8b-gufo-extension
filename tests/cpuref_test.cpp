// CPU fp32 forward of Qwen3-Reranker-8B on a few r8b pairs, in the engine's
// layout, against the transformers FP32 reference (tests/goldens/r8b). A test
// oracle, never a shipped path: it reads the real checkpoint through the
// engine's weights index (shards), builds the engine's stacked, head-permuted
// qkv weight and permuted O columns (head split), runs two 16-over-8
// attention passes per layer as the kernels do, and scores with the two
// lm_head rows (untied head). A margin within --tol of the reference proves
// those three on the real weights without a GPU.
//
//   qwen3_reranker_8b_cpuref_test [--model DIR] [--goldens DIR] [--ids a,b]
//       [--layers N] [--model-order] [--both] [--threads N] [--tol X]
//       [--dump PATH]
//
// --model defaults to $QWEN3_RERANKER_8B_MODEL, --goldens to the in-tree
// tests/goldens/r8b; either absent: exit 77 (skipped). --layers N stops after
// N layers (then the final norm and the head; no reference check) for
// bisecting against `qwen3_reranker_8b_engine_test --layers N --dump`.
// --model-order runs the model's own grouping instead of the engine layout;
// --both runs both and requires them to agree.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <gufo/ext/json.hpp>
#include "src/config.hpp"
#include "tests/support/cpu_forward.hpp"

#ifndef QWEN3_RERANKER_8B_GOLDENS_DIR
#define QWEN3_RERANKER_8B_GOLDENS_DIR ""
#endif

using namespace gufo::models::qwen3_reranker_8b;
namespace fs = std::filesystem;

namespace {
bool ReadFile(const fs::path& p, std::string* out) {
  std::ifstream f(p, std::ios::binary);
  if (!f)
    return false;
  std::stringstream s;
  s << f.rdbuf();
  *out = s.str();
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  std::string model, goldens = std::string(QWEN3_RERANKER_8B_GOLDENS_DIR) + "/r8b",
                     ids = "q02-d7,q01-d2", dump;
  int layers = 0, threads = 8;
  double tol = 2e-3;
  bool model_order = false, both = false;
  if (const char* e = std::getenv("QWEN3_RERANKER_8B_MODEL"))
    model = e;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--model")
      model = next();
    else if (a == "--goldens")
      goldens = next();
    else if (a == "--ids")
      ids = next();
    else if (a == "--layers")
      layers = std::atoi(next().c_str());
    else if (a == "--threads")
      threads = std::max(1, std::atoi(next().c_str()));
    else if (a == "--tol")
      tol = std::atof(next().c_str());
    else if (a == "--model-order")
      model_order = true;
    else if (a == "--both")
      both = true;
    else if (a == "--dump")
      dump = next();
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (model.empty() || !fs::exists(fs::path(model) / "config.json")) {
    std::printf("SKIPPED cpuref_test: no model (set QWEN3_RERANKER_8B_MODEL "
                "or --model)\n");
    return 77;
  }
  std::string ids_text, ref_text;
  if (!ReadFile(fs::path(goldens) / "hf_ids.json", &ids_text) ||
      !ReadFile(fs::path(goldens) / "ref_fp32.json", &ref_text)) {
    std::printf("SKIPPED cpuref_test: no hf_ids.json / ref_fp32.json in the "
                "goldens directory (--goldens)\n");
    return 77;
  }
  ModelConfig cfg;
  std::string err;
  if (!ReadModelConfig(model, &cfg, &err) || !SupportedShape(cfg, &err)) {
    std::fprintf(stderr, "config: %s\n", err.c_str());
    return 1;
  }
  cpuref::CpuForwardOptions o;
  o.layers = layers;
  o.threads = threads;
  bool present = false;
  if (!ReadLogitScoreIds(model, &o.yes_id, &o.no_id, &present, &err)) {
    std::fprintf(stderr, "1_LogitScore: %s\n", err.c_str());
    return 1;
  }
  const auto id_json = gufo::json::parse(ids_text);
  const auto ref_json = gufo::json::parse(ref_text);
  std::vector<std::string> names;
  std::vector<std::vector<std::int32_t>> seqs;
  {
    std::stringstream ss(ids);
    for (std::string id; std::getline(ss, id, ',');) {
      const auto* toks = id_json.find(id);
      if (toks == nullptr) {
        std::fprintf(stderr, "no pair %s in hf_ids.json\n", id.c_str());
        return 1;
      }
      std::vector<std::int32_t> s;
      for (const auto& t : toks->items())
        s.push_back(static_cast<std::int32_t>(t.as_double()));
      names.push_back(id);
      seqs.push_back(std::move(s));
    }
  }
  auto run = [&](bool engine_layout) {
    o.engine_layout = engine_layout;
    const auto t0 = std::chrono::steady_clock::now();
    auto r = cpuref::CpuForward(model, cfg, seqs, o);
    std::printf("%s layout: %zu pairs, %d layers, %.1f s\n",
                engine_layout ? "engine" : "model", seqs.size(),
                layers > 0 ? std::min(layers, cfg.layers) : cfg.layers,
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              t0)
                    .count());
    return r;
  };
  std::vector<cpuref::CpuPairResult> res;
  std::vector<cpuref::CpuPairResult> alt;
  try {
    res = run(!model_order);
    if (both)
      alt = run(model_order);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "cpu forward: %s\n", ex.what());
    return 1;
  }
  bool ok = true;
  for (std::size_t i = 0; i < res.size(); ++i) {
    const auto* ref = ref_json.find(names[i]);
    std::printf("  %-12s %4zu tok  margin %+.5f  l_yes %+.4f  l_no %+.4f",
                names[i].c_str(), seqs[i].size(), res[i].margin, res[i].l_yes,
                res[i].l_no);
    if (layers == 0 && ref != nullptr && ref->find("margin") != nullptr) {
      const double rm = ref->find("margin")->as_double();
      const double d = std::fabs(res[i].margin - rm);
      std::printf("  ref %+.5f  |diff| %.2e  %s", rm, d,
                  d <= tol ? "ok" : "FAIL");
      ok = ok && d <= tol;
    }
    if (both) {
      const double d = std::fabs(res[i].margin - alt[i].margin);
      std::printf("  other layout |diff| %.2e", d);
      ok = ok && d <= 1e-3;
    }
    std::printf("\n");
  }
  if (!dump.empty()) {
    std::ofstream f(dump);
    f << "{\n";
    for (std::size_t i = 0; i < res.size(); ++i) {
      char buf[256];
      std::snprintf(buf, sizeof buf,
                    "%s\"%s\": {\"margin\": %.9g, \"l_yes\": %.9g, "
                    "\"l_no\": %.9g}",
                    i ? ",\n" : "", names[i].c_str(), res[i].margin,
                    res[i].l_yes, res[i].l_no);
      f << buf;
    }
    f << "\n}\n";
  }
  std::printf("RESULT cpuref_test %s layers=%d tol=%g\n", ok ? "PASS" : "FAIL",
              layers, tol);
  return ok ? 0 : 1;
}
