// Engine timing and margin dumps, run by hand on the GPU: load seconds, device
// bytes (weights and peak scratch), tokens per second. The dumps are the byte
// gate of the numerical contract (tests/oracle/bytecmp.py) and the input of
// tests/oracle/compare_ref.py.
//
//   qwen3_reranker_8b_bench --model DIR --ids IDS [--only id,id]
//       [--pairs PAIRS --query-set SET] [--out DUMP] [--json PATH]
//       [--batch N] [--kv-slots N] [--no-trim] [--safe] [--layers N]
//       [--repeat N] [--replicate N] [--profile]
//       [--order reverse|shuffle:SEED] [--shared-prefix N|auto]
//
// IDS: {"<id>": [token ids], ...}, for example tests/goldens/r8b/hf_ids.json.
// PAIRS (pairs.json of the same set) with --query-set keeps the pairs of one
// query set (r8b: q00..q03 ten documents each, t00 forty documents).
// DUMP: {"<id>": {"margin", "l_yes", "l_no", "bits"}}; `bits` is the margin's
// IEEE-754 pattern, so byte-identical dumps compare equal by `bits`.
// JSON: {"load_seconds", "weight_bytes", "device_bytes", "pairs", "tokens",
// "runs": [{"seconds", "tokens_per_second"}], options}.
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

using namespace gufo::models::qwen3_reranker_8b;

int main(int argc, char** argv) {
  std::string model, ids_path, out_path, only, order, pairs_path, query_set,
      json_path;
  EngineOptions opts;
  int repeat = 1;
  int replicate = 1;
  // --shared-prefix N, or auto: the canonical boundary of the first selected
  // pair (meaningful when --only selects one query set).
  long shared = 0;
  bool shared_auto = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--model")
      model = next();
    else if (a == "--ids")
      ids_path = next();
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
    else if (a == "--batch")
      opts.max_batch_tokens = std::atoi(next().c_str());
    else if (a == "--kv-slots")
      opts.max_kv_slots = std::atoi(next().c_str());
    else if (a == "--no-trim")
      opts.last_layer_trim = false;
    else if (a == "--safe") {  // one pair per forward, no trim
      opts.max_batch_tokens = 1;
      opts.last_layer_trim = false;
    } else if (a == "--layers")  // bisecting: the first N layers only
      opts.layers = std::atoi(next().c_str());
    else if (a == "--profile")
      opts.profile = true;
    else if (a == "--repeat")
      repeat = std::atoi(next().c_str());
    else if (a == "--replicate")  // the selected list N times (timing payloads)
      replicate = std::atoi(next().c_str());
    else if (a == "--shared-prefix") {
      const std::string v = next();
      if (v == "auto")
        shared_auto = true;
      else
        shared = std::atol(v.c_str());
    } else if (a == "--order")
      order = next();
    else {
      std::fprintf(stderr, "unknown arg %s\n", a.c_str());
      return 2;
    }
  }
  if (model.empty() || ids_path.empty()) {
    std::fprintf(stderr, "need --model and --ids\n");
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
  auto eng = Engine::Create(model, opts, &err);
  if (!eng) {
    std::fprintf(stderr, "create failed: %s\n", err.c_str());
    return 1;
  }
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  std::fprintf(stderr, "loaded in %.2f s, weight bytes %.3f GiB\n", load_s,
               static_cast<double>(eng->WeightBytes()) / (1 << 30));
  std::printf("LOAD sec=%.2f weight_bytes=%zu\n", load_s, eng->WeightBytes());
  std::vector<std::pair<double, double>> runs;  // seconds, tokens per second
  if (shared_auto) {  // the canonical boundary of the first selected pair (only
                      // meaningful with --only of one query set)
    shared = run.empty() ? 0 : static_cast<long>(eng->Boundary(run[0]));
    std::fprintf(stderr, "shared prefix: %ld tokens\n", shared);
  }
  std::vector<PairScore> res;
  for (int r = 0; r < repeat; ++r) {
    eng->ResetProfile();
    const auto a = std::chrono::steady_clock::now();
    const auto st =
        eng->Score(run, nullptr, &res, &err, static_cast<std::size_t>(shared));
    const double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - a)
            .count();
    if (st != Status::kOk) {
      std::fprintf(stderr, "score failed: %s\n", err.c_str());
      return 1;
    }
    std::printf("RESULT rep=%d pairs=%zu tokens=%zu sec=%.4f tok_s=%.0f "
                "device_bytes=%zu\n",
                r, run.size(), total_tokens, sec,
                static_cast<double>(total_tokens) / sec, eng->DeviceBytes());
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
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "{\n\"load_seconds\": %.3f,\n\"weight_bytes\": %zu,\n"
                  "\"device_bytes\": %zu,\n\"pairs\": %zu,\n\"tokens\": "
                  "%zu,\n\"max_batch_tokens\": %d,\n\"max_kv_slots\": %d,\n"
                  "\"last_layer_trim\": %s,\n\"shared_prefix\": %ld,\n"
                  "\"layers\": %d,\n\"runs\": [",
                  load_s, eng->WeightBytes(), eng->DeviceBytes(), run.size(),
                  total_tokens, opts.max_batch_tokens, opts.max_kv_slots,
                  opts.last_layer_trim ? "true" : "false", shared,
                  opts.layers);
    o << buf;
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
    std::vector<std::size_t> order_out(names.size());
    std::iota(order_out.begin(), order_out.end(), 0);
    for (std::size_t pos = 0; pos < run.size(); ++pos) {
      const std::size_t src = run_src[pos];
      if (seen[src]++)
        continue;
      (void)order_out;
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
