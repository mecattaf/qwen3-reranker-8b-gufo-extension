// Engine timing and margin dumps, run by hand on the GPU: load seconds, device
// bytes (weights and peak scratch), tokens per second. The dumps are the byte
// gate of the numerical contract (tests/oracle/bytecmp.py) and the input of
// tests/oracle/compare_ref.py.
//
//   qwen3_reranker_8b_bench --model DIR --ids IDS [--weights q8_0|bf16]
//       [--only id,id] [--pairs PAIRS --query-set SET] [--out DUMP]
//       [--json PATH] [--batch N] [--kv-slots N] [--no-trim] [--safe]
//       [--layers N] [--repeat N] [--replicate N] [--profile]
//       [--order reverse|shuffle:SEED] [--shared-prefix N|auto]
//
// --weights bf16 (default) times the BF16 engine; q8_0 the Q8_0 engine
// (src/q8/engine_q8.hpp). With q8_0, --batch N sets the device batch in
// tokens (at most the scratch rows), --safe runs one pair per forward and
// --layers N bisects; --kv-slots, --no-trim, --profile and --shared-prefix
// belong to the BF16 engine and are refused. The q8_0 load line splits the
// load seconds (open, read, quantize, upload, scratch, warm-up).
//
// IDS: {"<id>": [token ids], ...}, for example tests/goldens/r8b/hf_ids.json.
// PAIRS (pairs.json of the same set) with --query-set keeps the pairs of one
// query set (r8b: q00..q03 ten documents each, t00 forty documents).
// DUMP: {"<id>": {"margin", "l_yes", "l_no", "bits"}}; `bits` is the margin's
// IEEE-754 pattern, so byte-identical dumps compare equal by `bits`.
// JSON: {"weights", "load_seconds", "weight_bytes", "device_bytes", "pairs",
// "tokens", "runs": [{"seconds", "tokens_per_second"}], options}; with q8_0
// also "load" (the split seconds), "scratch_bytes" and "batch_tokens".
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <numeric>
#include <random>
#include <set>
#include <sstream>

#include "src/engine.hpp"
#include "src/q8/engine_q8.hpp"

using namespace gufo::models::qwen3_reranker_8b;

namespace {

void Usage(const char* argv0, FILE* to) {
  std::fprintf(
      to,
      "usage: %s --model DIR --ids IDS [--weights q8_0|bf16] [--only id,id] "
      "[--pairs PAIRS --query-set SET] [--out DUMP] [--json PATH] "
      "[--batch N] [--kv-slots N] [--no-trim] [--safe] [--layers N] "
      "[--repeat N] [--replicate N] [--profile] "
      "[--order reverse|shuffle:SEED] [--shared-prefix N|auto]\n"
      "  --weights bf16 (default): the BF16 engine\n"
      "  --weights q8_0: the Q8_0 engine (linears quantized at load); "
      "--batch, --safe and --layers apply, --kv-slots, --no-trim, --profile "
      "and --shared-prefix are BF16 only\n",
      argv0);
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, ids_path, out_path, only, order, pairs_path, query_set,
      json_path;
  std::string weights = "bf16";
  EngineOptions opts;
  int repeat = 1;
  int replicate = 1;
  // --shared-prefix N, or auto: the canonical boundary of the first selected
  // pair (meaningful when --only selects one query set).
  long shared = 0;
  bool shared_auto = false;
  // q8_0: tokens per device batch (0 = the engine's default, the scratch
  // rows), and the first BF16-only option given.
  int q8_batch = 0;
  std::string bf16_only;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--model")
      model = next();
    else if (a == "--ids")
      ids_path = next();
    else if (a == "--weights")
      weights = next();
    else if (a == "--out")
      out_path = next();
    else if (a == "--only")
      only = next();
    else if (a == "--pairs")
      pairs_path = next();
    else if (a == "--query-set")
      query_set = next();
    else if (a == "--json")
      json_path = next();
    else if (a == "--batch") {
      opts.max_batch_tokens = std::atoi(next().c_str());
      q8_batch = opts.max_batch_tokens;
    } else if (a == "--kv-slots") {
      opts.max_kv_slots = std::atoi(next().c_str());
      bf16_only = a;
    } else if (a == "--no-trim") {
      opts.last_layer_trim = false;
      bf16_only = a;
    } else if (a == "--safe") {  // one pair per forward, no trim
      opts.max_batch_tokens = 1;
      opts.last_layer_trim = false;
      q8_batch = 1;
    } else if (a == "--layers")  // bisecting: the first N layers only
      opts.layers = std::atoi(next().c_str());
    else if (a == "--profile") {
      opts.profile = true;
      bf16_only = a;
    } else if (a == "--repeat")
      repeat = std::atoi(next().c_str());
    else if (a == "--replicate")  // the selected list N times (timing payloads)
      replicate = std::atoi(next().c_str());
    else if (a == "--shared-prefix") {
      const std::string v = next();
      if (v == "auto")
        shared_auto = true;
      else
        shared = std::atol(v.c_str());
      bf16_only = a;
    } else if (a == "--order")
      order = next();
    else if (a == "--help" || a == "-h") {
      Usage(argv[0], stdout);
      return 0;
    } else {
      std::fprintf(stderr, "unknown arg %s\n", a.c_str());
      Usage(argv[0], stderr);
      return 2;
    }
  }
  if (weights != "bf16" && weights != "q8_0") {
    std::fprintf(stderr, "--weights takes q8_0 or bf16, not %s\n",
                 weights.c_str());
    return 2;
  }
  const bool q8 = weights == "q8_0";
  if (q8 && !bf16_only.empty()) {
    std::fprintf(stderr, "%s applies to the BF16 engine only (--weights bf16)\n",
                 bf16_only.c_str());
    return 2;
  }
  if (model.empty() || ids_path.empty()) {
    std::fprintf(stderr, "need --model and --ids\n");
    Usage(argv[0], stderr);
    return 2;
  }
  std::ifstream f(ids_path);
  std::stringstream ss;
  ss << f.rdbuf();
  const auto root = gufo::json::parse(ss.str());
  std::set<std::string> want;
  if (!only.empty()) {
    std::stringstream os(only);
    for (std::string t; std::getline(os, t, ',');)
      want.insert(t);
  }
  if (!query_set.empty()) {
    if (pairs_path.empty()) {
      std::fprintf(stderr, "--query-set needs --pairs\n");
      return 2;
    }
    std::ifstream pf(pairs_path);
    std::stringstream ps;
    ps << pf.rdbuf();
    const auto pairs = gufo::json::parse(ps.str());
    for (const auto& p : pairs.items())
      if (p.find("set") != nullptr && p.find("set")->str() == query_set)
        want.insert(p.find("id")->str());
    if (want.empty()) {
      std::fprintf(stderr, "no pair of query set %s in %s\n",
                   query_set.c_str(), pairs_path.c_str());
      return 2;
    }
  }
  std::vector<std::string> names;
  std::vector<std::vector<std::int32_t>> seqs;
  for (const auto& kv : root.members()) {
    if (!want.empty() && !want.count(kv.first))
      continue;
    names.push_back(kv.first);
    std::vector<std::int32_t> s;
    for (const auto& v : kv.second.items())
      s.push_back(static_cast<std::int32_t>(v.as_double()));
    seqs.push_back(std::move(s));
  }
  std::vector<std::size_t> perm(names.size());
  std::iota(perm.begin(), perm.end(), 0);
  if (order == "reverse")
    std::reverse(perm.begin(), perm.end());
  else if (order.rfind("shuffle:", 0) == 0)
    std::shuffle(perm.begin(), perm.end(),
                 std::mt19937(std::atoi(order.c_str() + 8)));
  std::vector<std::vector<std::int32_t>> run;
  std::vector<std::size_t> run_src;
  for (int r = 0; r < replicate; ++r) {
    for (auto p : perm) {
      run.push_back(seqs[p]);
      run_src.push_back(p);
    }
  }
  std::size_t total_tokens = 0;
  for (const auto& s : run)
    total_tokens += s.size();

  std::string err;
  auto t0 = std::chrono::steady_clock::now();
  std::unique_ptr<Engine> eng;
  std::unique_ptr<Q8Engine> q8eng;
  if (q8) {
    Q8EngineOptions qo;
    qo.layers = opts.layers;
    q8eng = Q8Engine::Create(model, qo, &err);
    if (q8eng && q8_batch > 0)
      q8eng->SetBatchTokens(q8_batch);
  } else {
    eng = Engine::Create(model, opts, &err);
  }
  if (!eng && !q8eng) {
    std::fprintf(stderr, "create failed: %s\n", err.c_str());
    return 1;
  }
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  const auto weight_bytes = [&] {
    return q8 ? q8eng->WeightBytes() : eng->WeightBytes();
  };
  const auto device_bytes = [&] {
    return q8 ? q8eng->DeviceBytes() : eng->DeviceBytes();
  };
  std::fprintf(stderr, "loaded in %.2f s (%s), weight bytes %.3f GiB\n", load_s,
               weights.c_str(),
               static_cast<double>(weight_bytes()) / (1 << 30));
  std::printf("LOAD sec=%.2f weight_bytes=%zu weights=%s\n", load_s,
              weight_bytes(), weights.c_str());
  if (q8) {
    const Q8LoadReport& r = q8eng->load_report();
    std::printf(
        "LOAD_Q8 open=%.2f read=%.2f quantize=%.2f upload=%.2f scratch=%.2f "
        "warmup=%.2f total=%.2f weight_bytes=%zu scratch_bytes=%zu "
        "batch_tokens=%d quantize_threads=%u managed_fallback=%d\n",
        r.open_seconds, r.read_seconds, r.quantize_seconds, r.upload_seconds,
        r.scratch_seconds, r.warmup_seconds, r.total_seconds, r.weight_bytes,
        r.scratch_bytes, q8eng->batch_tokens(), r.quantize_threads,
        r.managed_fallback ? 1 : 0);
  }
  std::vector<std::pair<double, double>> runs;  // seconds, tokens per second
  if (shared_auto) {  // the canonical boundary of the first selected pair (only
                      // meaningful with --only of one query set)
    shared = run.empty() ? 0 : static_cast<long>(eng->Boundary(run[0]));
    std::fprintf(stderr, "shared prefix: %ld tokens\n", shared);
  }
  std::vector<PairScore> res;
  for (int r = 0; r < repeat; ++r) {
    if (!q8)
      eng->ResetProfile();
    const auto a = std::chrono::steady_clock::now();
    const auto st =
        q8 ? q8eng->Score(run, nullptr, &res, &err)
           : eng->Score(run, nullptr, &res, &err,
                        static_cast<std::size_t>(shared));
    const double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - a)
            .count();
    if (st != Status::kOk) {
      std::fprintf(stderr, "score failed: %s\n", err.c_str());
      return 1;
    }
    std::printf("RESULT rep=%d pairs=%zu tokens=%zu sec=%.4f tok_s=%.0f "
                "device_bytes=%zu weights=%s\n",
                r, run.size(), total_tokens, sec,
                static_cast<double>(total_tokens) / sec, device_bytes(),
                weights.c_str());
    runs.emplace_back(sec, static_cast<double>(total_tokens) / sec);
    if (opts.profile) {
      double sum = 0;
      for (const auto& kv : eng->Profile())
        sum += kv.second;
      for (const auto& kv : eng->Profile())
        std::printf("PROFILE %-14s %9.2f ms %5.1f%%\n", kv.first.c_str(),
                    kv.second, 100 * kv.second / sum);
    }
  }
  if (!json_path.empty()) {
    std::ofstream o(json_path);
    char buf[1024];
    std::snprintf(buf, sizeof buf,
                  "{\n\"weights\": \"%s\",\n\"load_seconds\": %.3f,\n"
                  "\"weight_bytes\": %zu,\n"
                  "\"device_bytes\": %zu,\n\"pairs\": %zu,\n\"tokens\": "
                  "%zu,\n\"max_batch_tokens\": %d,\n\"max_kv_slots\": %d,\n"
                  "\"last_layer_trim\": %s,\n\"shared_prefix\": %ld,\n"
                  "\"layers\": %d,\n",
                  weights.c_str(), load_s, weight_bytes(), device_bytes(),
                  run.size(), total_tokens,
                  q8 ? q8eng->batch_tokens() : opts.max_batch_tokens,
                  q8 ? 0 : opts.max_kv_slots,
                  q8 ? "false" : (opts.last_layer_trim ? "true" : "false"),
                  q8 ? 0L : shared, opts.layers);
    o << buf;
    if (q8) {
      const Q8LoadReport& r = q8eng->load_report();
      std::snprintf(
          buf, sizeof buf,
          "\"load\": {\"open_seconds\": %.3f, \"read_seconds\": %.3f, "
          "\"quantize_seconds\": %.3f, \"upload_seconds\": %.3f, "
          "\"scratch_seconds\": %.3f, \"warmup_seconds\": %.3f, "
          "\"total_seconds\": %.3f, \"quantize_threads\": %u, "
          "\"managed_fallback\": %s},\n\"scratch_bytes\": %zu,\n"
          "\"batch_tokens\": %d,\n",
          r.open_seconds, r.read_seconds, r.quantize_seconds,
          r.upload_seconds, r.scratch_seconds, r.warmup_seconds,
          r.total_seconds, r.quantize_threads,
          r.managed_fallback ? "true" : "false", r.scratch_bytes,
          q8eng->batch_tokens());
      o << buf;
    }
    o << "\"runs\": [";
    for (std::size_t i = 0; i < runs.size(); ++i) {
      std::snprintf(buf, sizeof buf,
                    "%s{\"seconds\": %.4f, \"tokens_per_second\": %.1f}",
                    i ? ", " : "", runs[i].first, runs[i].second);
      o << buf;
    }
    o << "]\n}\n";
  }
  if (!out_path.empty()) {
    std::ofstream o(out_path);
    o << "{\n";
    // output keyed by name, in the original (not permuted) order; first
    // occurrence per name
    std::vector<int> seen(names.size(), 0);
    bool first = true;
    for (std::size_t pos = 0; pos < run.size(); ++pos) {
      const std::size_t src = run_src[pos];
      if (seen[src]++)
        continue;
      std::uint32_t bits;
      std::memcpy(&bits, &res[pos].margin, 4);
      char buf[256];
      std::snprintf(buf, sizeof buf,
                    "%s\"%s\": {\"margin\": %.9g, \"l_yes\": %.9g, \"l_no\": "
                    "%.9g, \"bits\": \"0x%08x\"}",
                    first ? "" : ",\n", names[src].c_str(), res[pos].margin,
                    res[pos].l_yes, res[pos].l_no, bits);
      o << buf;
      first = false;
    }
    o << "\n}\n";
  }
  return 0;
}
