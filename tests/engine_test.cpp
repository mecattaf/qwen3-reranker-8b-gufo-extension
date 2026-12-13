// GPU test of the Qwen3-Reranker-8B engine against the frozen FP32
// transformers reference (tests/goldens/<set>, default r8b: pairs.json,
// hf_ids.json, ref_fp32.json).
//
//   qwen3_reranker_8b_engine_test [--model DIR] [--set NAME] [--goldens DIR]
//       [--weights q8_0|bf16] [--safe] [--no-g2] [--report PATH]
//       [--dump PATH] [--layers N]
//
// --weights picks the engine: bf16 (default) is the BF16 engine
// (src/engine.hpp), q8_0 the Q8_0 engine (src/q8/engine_q8.hpp, linears
// quantized at load). With q8_0 the accuracy gates G1 and G1r are the same,
// and G2q replaces G2 (the Q8 engine is not bit-exact across batch shapes):
//   G2q on the same up to 16 pairs of <= 1,300 tokens: packed against each
//       pair alone, and the request split in two at 1, 5, 8 and 15, max
//       |dmargin| <= 0.002 each. Also checked with q8_0: a cancelled request
//       reports kCancelled and the next request is unchanged.
//
// Gates (the plan's section 1.5):
//   G1  Gufo's own 0.6B thresholds: every pair |dmargin| <= 0.15, mean <=
//       0.030, p99 <= 0.10, pairs of 1,000 tokens or more <= 0.10, documents
//       more than 0.15 apart in fp32 keep their order, top-1 per query (fp32
//       top-2 within 0.15 exempt), top-5/10 sets (0.15 exempt), Kendall tau >=
//       0.98 on 40-document queries.
//   G1r the pre-decided relaxation, reported separately: every pair <= 0.30,
//       mean <= 0.060, |dP(yes)| <= 0.03 on every pair, the rank rules with a
//       0.30 exemption, tau >= 0.97.
//   G2  exactness on up to 16 pairs of <= 1,300 tokens and every query set:
//       packed == alone, shared prefix == none, trimmed last layer ==
//       untrimmed (identical bits), plus the in-tree order, split, budget and
//       cancellation checks.
//
// --safe scores the accuracy set one pair per forward, without a shared
// prefix and without the last-layer trim. --layers N (bisecting) runs only
// the first N layers: no gate applies, only the dump is written.
// The reference may hold fewer pairs than pairs.json (a budget-stopped
// capture): only pairs present in all three files are scored.
// Exit: 0 when G1 and G2 (q8_0: G2q and the cancellation checks) pass, 1
// otherwise (the RESULT line and the report say which gate failed and
// whether G1r passed), 77 when the model or a golden file is absent, 2 for a
// usage error.
#include "src/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>

#include "src/hip/shape.hpp"
#include "src/q8/engine_q8.hpp"
#include "src/q8/engine_q8_weights.hpp"

using namespace gufo::models::qwen3_reranker_8b;

namespace {

struct Gate {
  const char* name;
  double hard, mean, p99, long_abs, gap, tau;
  bool p99_rule, long_rule, dp_rule;
  double dp;
};
// G1: QUALITY.md "Tolerances" of Gufo's 0.6B engine.
constexpr Gate kG1{"G1", 0.15, 0.030, 0.10, 0.10, 0.15, 0.98,
                   true, true, false, 0.0};
// G1r: the relaxation decided before any run (plan section 1.5).
constexpr Gate kG1r{"G1r", 0.30, 0.060, 0.0, 0.0, 0.30, 0.97,
                    false, false, true, 0.03};
constexpr std::size_t kLongTokens = 1000;
constexpr std::size_t kTauDocs = 40;

std::string Slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
std::uint32_t Bits(float f) {
  std::uint32_t b;
  std::memcpy(&b, &f, 4);
  return b;
}
double Sigmoid(double m) {
  return m >= 0 ? 1.0 / (1.0 + std::exp(-m))
                : std::exp(m) / (1.0 + std::exp(m));
}
std::string JsonStr(const std::string& s) {
  std::string o = "\"";
  for (const char c : s) {
    if (c == '"' || c == '\\') {
      o += '\\';
      o += c;
    } else if (static_cast<unsigned char>(c) < 0x20) {
      char b[8];
      std::snprintf(b, sizeof b, "\\u%04x", c);
      o += b;
    } else {
      o += c;
    }
  }
  return o + "\"";
}
std::string Num(double v) {
  if (!std::isfinite(v))
    return "null";
  char b[64];
  std::snprintf(b, sizeof b, "%.9g", v);
  return b;
}

// A list of named checks of one gate, printed as they are made.
struct Checks {
  std::string gate;
  std::vector<std::pair<std::string, bool>> items;
  std::vector<std::string> not_applicable;
  bool Pass() const {
    return std::all_of(items.begin(), items.end(),
                       [](const auto& c) { return c.second; });
  }
  void Check(bool ok, const std::string& what) {
    std::printf("%-4s %s  %s\n", ok ? "PASS" : "FAIL", gate.c_str(),
                what.c_str());
    items.emplace_back(what, ok);
  }
  void NotApplicable(const std::string& what, const std::string& why) {
    std::printf("N/A  %s  %s (%s)\n", gate.c_str(), what.c_str(), why.c_str());
    not_applicable.push_back(what + " (" + why + ")");
  }
  std::string Json() const {
    std::string o = "{\"pass\": " + std::string(Pass() ? "true" : "false") +
                    ", \"checks\": [";
    for (std::size_t i = 0; i < items.size(); ++i)
      o += (i ? ", " : "") + std::string("{\"name\": ") +
           JsonStr(items[i].first) +
           ", \"pass\": " + (items[i].second ? "true" : "false") + "}";
    o += "], \"not_applicable\": [";
    for (std::size_t i = 0; i < not_applicable.size(); ++i)
      o += (i ? ", " : "") + JsonStr(not_applicable[i]);
    return o + "]";
  }
};

using Seqs = std::vector<std::vector<std::int32_t>>;

struct Set {
  std::string name;
  std::size_t pairs_listed{0};
  std::vector<std::string> ids;
  Seqs seqs;
  std::vector<double> ref;
  std::vector<std::string> query;  // query-set id per pair
  std::vector<PairScore> res;
};

// 0: loaded; 77: a file is absent; 1: malformed.
int LoadSet(const std::string& dir, Set* s, std::string* why) {
  for (const char* f : {"pairs.json", "hf_ids.json", "ref_fp32.json"}) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(dir + "/" + f, ec)) {
      *why = dir + "/" + f + " is absent";
      return 77;
    }
  }
  try {
    const auto pairs = gufo::json::parse(Slurp(dir + "/pairs.json"));
    const auto ids = gufo::json::parse(Slurp(dir + "/hf_ids.json"));
    const auto ref = gufo::json::parse(Slurp(dir + "/ref_fp32.json"));
    for (const auto& p : pairs.items()) {
      ++s->pairs_listed;
      const std::string id = p.find("id")->str();
      const auto* tok = ids.find(id);
      const auto* r = ref.find(id);
      if (tok == nullptr || r == nullptr || r->find("margin") == nullptr ||
          !r->find("margin")->is_number())
        continue;
      std::vector<std::int32_t> q;
      for (const auto& v : tok->items())
        q.push_back(static_cast<std::int32_t>(v.as_double()));
      s->ids.push_back(id);
      s->seqs.push_back(std::move(q));
      s->ref.push_back(r->find("margin")->as_double());
      s->query.push_back(p.find("set")->str());
    }
  } catch (const std::exception& e) {
    *why = dir + ": " + e.what();
    return 1;
  }
  if (s->ids.empty()) {
    *why = dir + ": no pair has both token ids and a reference margin";
    return 1;
  }
  return 0;
}

struct Stats {
  double mean{0}, p99{0}, max{0}, long_max{0}, dp_max{0}, tau_mean{0},
      tau_min{1};
  std::string max_id;
  std::size_t n_long{0}, gap_viol{0}, top1_bad{0}, topk_bad{0}, tau_bad{0},
      big{0}, queries{0};
};

// The accuracy and rank rules of one gate.
Stats Evaluate(const Set& s, const Gate& g, Checks* c) {
  const std::size_t n = s.ids.size();
  std::vector<double> d(n);
  Stats st;
  double sum = 0;
  std::size_t worst = 0;
  for (std::size_t i = 0; i < n; ++i) {
    d[i] = std::fabs(s.res[i].margin - s.ref[i]);
    sum += d[i];
    if (d[i] > d[worst])
      worst = i;
    if (s.seqs[i].size() >= kLongTokens) {
      st.long_max = std::max(st.long_max, d[i]);
      ++st.n_long;
    }
    st.dp_max = std::max(
        st.dp_max, std::fabs(Sigmoid(s.res[i].margin) - Sigmoid(s.ref[i])));
  }
  std::vector<double> sorted = d;
  std::sort(sorted.begin(), sorted.end());
  st.p99 = sorted[std::min(
      n - 1,
      static_cast<std::size_t>(std::ceil(0.99 * static_cast<double>(n))) - 1)];
  st.mean = sum / static_cast<double>(n);
  st.max = d[worst];
  st.max_id = s.ids[worst];
  std::printf(
      "[%s %s] %zu pairs: |dmargin| mean %.4f p99 %.4f max %.4f (%s, %zu tok), "
      "long(>=%zu tok, %zu pairs) max %.4f, |dP(yes)| max %.4f\n",
      g.name, s.name.c_str(), n, st.mean, st.p99, st.max, st.max_id.c_str(),
      s.seqs[worst].size(), kLongTokens, st.n_long, st.long_max, st.dp_max);
  char buf[96];
  std::snprintf(buf, sizeof buf, "every pair |dmargin| <= %.2f", g.hard);
  c->Check(st.max <= g.hard, buf);
  std::snprintf(buf, sizeof buf, "mean |dmargin| <= %.3f", g.mean);
  c->Check(st.mean <= g.mean, buf);
  if (g.p99_rule) {
    std::snprintf(buf, sizeof buf, "p99 |dmargin| <= %.2f", g.p99);
    c->Check(st.p99 <= g.p99, buf);
  }
  if (g.long_rule) {
    std::snprintf(buf, sizeof buf, "pairs of >= 1,000 tokens within %.2f",
                  g.long_abs);
    if (st.n_long > 0)
      c->Check(st.long_max <= g.long_abs, buf);
    else
      c->NotApplicable(buf, "no pair of 1,000 tokens in the reference");
  }
  if (g.dp_rule) {
    std::snprintf(buf, sizeof buf, "every pair |dP(yes)| <= %.2f", g.dp);
    c->Check(st.dp_max <= g.dp, buf);
  }
  std::map<std::string, std::vector<std::size_t>> by_q;
  for (std::size_t i = 0; i < n; ++i)
    by_q[s.query[i]].push_back(i);
  st.queries = by_q.size();
  double tau_sum = 0;
  for (const auto& kv : by_q) {
    const auto& v = kv.second;
    auto eng = [&](std::size_t i) {
      return static_cast<double>(s.res[i].margin);
    };
    int con = 0, dis = 0;
    for (std::size_t a = 0; a < v.size(); ++a)
      for (std::size_t b = a + 1; b < v.size(); ++b) {
        const double r = s.ref[v[a]] - s.ref[v[b]], e = eng(v[a]) - eng(v[b]);
        if (std::fabs(r) > g.gap && r * e <= 0)
          ++st.gap_viol;
        if (r * e > 0)
          ++con;
        else if (r * e < 0)
          ++dis;
      }
    std::vector<std::size_t> rord = v, eord = v;
    std::sort(rord.begin(), rord.end(), [&](std::size_t a, std::size_t b) {
      return s.ref[a] > s.ref[b];
    });
    std::sort(eord.begin(), eord.end(),
              [&](std::size_t a, std::size_t b) { return eng(a) > eng(b); });
    if (v.size() >= 2) {
      const bool tie = s.ref[rord[0]] - s.ref[rord[1]] < g.gap;
      if (!(eord[0] == rord[0] || (tie && eord[0] == rord[1])))
        ++st.top1_bad;
    }
    for (std::size_t k : {5u, 10u}) {
      if (v.size() <= k)
        continue;
      std::set<std::size_t> rs(rord.begin(), rord.begin() + k),
          es(eord.begin(), eord.begin() + k);
      const double kth = s.ref[rord[k - 1]], k1 = s.ref[rord[k]];
      for (auto i : rs)
        if (!es.count(i) && std::fabs(s.ref[i] - kth) > g.gap &&
            std::fabs(s.ref[i] - k1) > g.gap)
          ++st.topk_bad;
      for (auto i : es)
        if (!rs.count(i) && std::fabs(s.ref[i] - kth) > g.gap &&
            std::fabs(s.ref[i] - k1) > g.gap)
          ++st.topk_bad;
    }
    const double tau =
        static_cast<double>(con - dis) / std::max(1, con + dis);
    if (v.size() >= kTauDocs) {
      st.tau_min = std::min(st.tau_min, tau);
      tau_sum += tau;
      ++st.big;
      if (tau < g.tau)
        ++st.tau_bad;
    }
  }
  if (st.big)
    st.tau_mean = tau_sum / static_cast<double>(st.big);
  std::printf(
      "[%s %s] %zu queries: gap-rule violations %zu, top-1 mismatches %zu, "
      "top-5/10 set mismatches %zu",
      g.name, s.name.c_str(), st.queries, st.gap_viol, st.top1_bad,
      st.topk_bad);
  if (st.big)
    std::printf(", Kendall tau (40-doc queries) mean %.4f min %.4f",
                st.tau_mean, st.tau_min);
  std::printf("\n");
  std::snprintf(buf, sizeof buf,
                "pairs more than %.2f apart in fp32 keep their order", g.gap);
  c->Check(st.gap_viol == 0, buf);
  std::snprintf(buf, sizeof buf, "top-1 matches (fp32 ties within %.2f exempt)",
                g.gap);
  c->Check(st.top1_bad == 0, buf);
  std::snprintf(buf, sizeof buf,
                "top-5 and top-10 sets match (docs within %.2f of the cutoff "
                "exempt)",
                g.gap);
  c->Check(st.topk_bad == 0, buf);
  std::snprintf(buf, sizeof buf, "Kendall tau >= %.2f on every 40-doc query",
                g.tau);
  if (st.big > 0)
    c->Check(st.tau_bad == 0, buf);
  else
    c->NotApplicable(buf, "no query with 40 documents in the reference");
  return st;
}

std::string StatsJson(const Stats& st) {
  return "\"mean\": " + Num(st.mean) + ", \"p99\": " + Num(st.p99) +
         ", \"max\": " + Num(st.max) + ", \"max_id\": " + JsonStr(st.max_id) +
         ", \"long_pairs\": " + std::to_string(st.n_long) +
         ", \"long_max\": " + Num(st.long_max) +
         ", \"dp_yes_max\": " + Num(st.dp_max) +
         ", \"queries\": " + std::to_string(st.queries) +
         ", \"gap_violations\": " + std::to_string(st.gap_viol) +
         ", \"top1_mismatches\": " + std::to_string(st.top1_bad) +
         ", \"topk_mismatches\": " + std::to_string(st.topk_bad) +
         ", \"tau_queries\": " + std::to_string(st.big) +
         ", \"tau_mean\": " + (st.big ? Num(st.tau_mean) : "null") +
         ", \"tau_min\": " + (st.big ? Num(st.tau_min) : "null");
}

std::vector<std::uint32_t> Run(Engine& e, const Seqs& s,
                               const std::function<bool()>& c = nullptr,
                               Status* st = nullptr) {
  std::vector<PairScore> r;
  std::string err;
  const auto status = e.Score(s, c, &r, &err);
  if (st)
    *st = status;
  else if (status != Status::kOk) {
    std::printf("FAIL  Score: %s\n", err.c_str());
    std::exit(1);
  }
  std::vector<std::uint32_t> b;
  for (const auto& p : r)
    b.push_back(Bits(p.margin));
  return b;
}

// Shared prefix == full prefill, per query set (the shared prefix is the
// pairs' canonical boundary). `full` holds the set's scores without a prefix.
bool PrefixReuse(Engine& eng, const Set& s, const std::vector<PairScore>& full,
                 std::size_t* sets_checked, std::size_t* min_p) {
  std::map<std::string, std::vector<std::size_t>> by_q;
  for (std::size_t i = 0; i < s.ids.size(); ++i)
    by_q[s.query[i]].push_back(i);
  bool ok = true;
  std::string err;
  for (const auto& kv : by_q) {
    if (kv.second.size() < 2)
      continue;
    Seqs g;
    for (auto i : kv.second)
      g.push_back(s.seqs[i]);
    const std::size_t lcp = eng.Boundary(g[0]);
    bool same = lcp > 0;
    for (const auto& q : g)
      same = same && q.size() > lcp && eng.Boundary(q) == lcp &&
             std::equal(g[0].begin(),
                        g[0].begin() + static_cast<std::ptrdiff_t>(lcp),
                        q.begin());
    if (!same)
      return false;
    std::vector<PairScore> r;
    if (eng.Score(g, nullptr, &r, &err, lcp) != Status::kOk)
      return false;
    for (std::size_t j = 0; j < g.size(); ++j)
      ok &= Bits(r[j].margin) == Bits(full[kv.second[j]].margin);
    ++*sets_checked;
    *min_p = std::min(*min_p, lcp);
  }
  return ok;
}

// G2 on one loaded engine (options switched with SetOptions).
Checks RunG2(Engine& eng, const Set& s) {
  Checks c{"G2", {}, {}};
  const EngineOptions defaults;
  eng.SetOptions(defaults);
  std::vector<std::size_t> pick;
  for (std::size_t i = 0; i < s.seqs.size() && pick.size() < 16; ++i)
    if (s.seqs[i].size() <= 1300)
      pick.push_back(i);
  Seqs sub;
  for (auto i : pick)
    sub.push_back(s.seqs[i]);
  if (sub.size() < 2) {
    c.Check(false, "at least two pairs of <= 1,300 tokens for the checks");
    return c;
  }
  const auto base = Run(eng, sub);
  auto same = [&](const std::vector<std::uint32_t>& got,
                  const std::vector<std::size_t>& order) {
    for (std::size_t k = 0; k < order.size(); ++k)
      if (got[k] != base[order[k]])
        return false;
    return true;
  };
  {
    bool ok = true;
    for (std::size_t i = 0; i < sub.size(); ++i)
      ok &= Run(eng, Seqs{sub[i]})[0] == base[i];
    c.Check(ok, "packed == alone (" + std::to_string(sub.size()) + " pairs)");
  }
  for (int seed : {0, 1, 2}) {
    std::vector<std::size_t> order(sub.size());
    std::iota(order.begin(), order.end(), 0);
    if (seed == 0)
      std::reverse(order.begin(), order.end());
    else
      std::shuffle(order.begin(), order.end(), std::mt19937(seed));
    Seqs s2;
    for (auto o : order)
      s2.push_back(sub[o]);
    c.Check(same(Run(eng, s2), order),
            seed == 0 ? "reversed document order"
                      : "shuffled document order, seed " +
                            std::to_string(seed));
  }
  {
    bool ok = true;
    for (std::size_t cut : {1u, 5u, 8u, 15u}) {
      if (cut >= sub.size())
        continue;
      Seqs a(sub.begin(), sub.begin() + static_cast<std::ptrdiff_t>(cut)),
          b(sub.begin() + static_cast<std::ptrdiff_t>(cut), sub.end());
      auto ra = Run(eng, a), rb = Run(eng, b);
      for (std::size_t i = 0; i < a.size(); ++i)
        ok &= ra[i] == base[i];
      for (std::size_t i = 0; i < b.size(); ++i)
        ok &= rb[i] == base[cut + i];
    }
    c.Check(ok,
            "request split in two at 1, 5, 8, 15 (cross-request composition)");
  }
  for (int budget : {1300, 4000}) {
    EngineOptions o = defaults;
    o.max_batch_tokens = budget;
    eng.SetOptions(o);
    c.Check(Run(eng, sub) == base,
            "microbatch budget " + std::to_string(budget) + " tokens");
  }
  // Scores of the whole set without a prefix, for the prefix checks.
  std::vector<PairScore> full;
  std::string err;
  eng.SetOptions(defaults);
  const bool full_ok = eng.Score(s.seqs, nullptr, &full, &err) == Status::kOk;
  {
    EngineOptions o = defaults;
    o.max_kv_slots = 2048;
    eng.SetOptions(o);
    bool ok = full_ok && Run(eng, sub) == base;
    std::size_t checked = 0, min_p = 1u << 30;
    ok = ok && PrefixReuse(eng, s, full, &checked, &min_p) && checked > 0;
    c.Check(ok, "key-slot budget 2048 (full prefill and shared prefix)");
  }
  {
    EngineOptions o = defaults;
    o.last_layer_trim = false;
    eng.SetOptions(o);
    c.Check(Run(eng, sub) == base, "last-layer trim == untrimmed");
  }
  eng.SetOptions(defaults);
  {
    std::size_t checked = 0, min_p = 1u << 30;
    const bool ok =
        full_ok && PrefixReuse(eng, s, full, &checked, &min_p) && checked > 0;
    c.Check(ok, "shared prefix == none (" + std::to_string(checked) +
                    " query sets, shared prefix >= " +
                    std::to_string(checked ? min_p : 0) + " tokens)");
  }
  {
    int polls = 0;
    Status st = Status::kOk;
    (void)Run(eng, sub, [&] { return ++polls > 5; }, &st);
    c.Check(st == Status::kCancelled, "cancelled request reports kCancelled");
    c.Check(Run(eng, sub) == base,
            "request after a cancelled one is unchanged");
  }
  return c;
}

// The margin dump (compare_ref.py / bench format), both engines.
void WriteDump(const std::string& path, const Set& s) {
  std::ofstream o(path);
  o << "{\n";
  for (std::size_t i = 0; i < s.ids.size(); ++i) {
    char buf[160];
    std::snprintf(buf, sizeof buf,
                  "\"margin\": %.9g, \"l_yes\": %.9g, \"l_no\": %.9g, "
                  "\"bits\": \"0x%08x\"}",
                  s.res[i].margin, s.res[i].l_yes, s.res[i].l_no,
                  Bits(s.res[i].margin));
    o << (i ? ",\n" : "") << JsonStr(s.ids[i]) << ": {" << buf;
  }
  o << "\n}\n";
}

// The report's per-pair section, both engines.
void WritePairs(std::ofstream& o, const Set& s) {
  o << ",\n\"pairs\": {\n";
  for (std::size_t i = 0; i < s.ids.size(); ++i) {
    o << (i ? ",\n" : "") << JsonStr(s.ids[i])
      << ": {\"margin\": " << Num(s.res[i].margin)
      << ", \"l_yes\": " << Num(s.res[i].l_yes)
      << ", \"l_no\": " << Num(s.res[i].l_no)
      << ", \"ref_margin\": " << Num(s.ref[i])
      << ", \"dmargin\": " << Num(s.res[i].margin - s.ref[i])
      << ", \"n_tokens\": " << s.seqs[i].size() << ", \"bits\": \"";
    char b[16];
    std::snprintf(b, sizeof b, "0x%08x", Bits(s.res[i].margin));
    o << b << "\"}";
  }
  o << "\n}\n}\n";
}

// ---- q8_0: the Q8_0 engine -------------------------------------------------

// G2q limit (plan section 1.7): packed against alone and a split request.
constexpr double kG2qLimit = 0.002;

std::vector<PairScore> RunQ8(Q8Engine& e, const Seqs& s,
                             const std::function<bool()>& c = nullptr,
                             Status* st = nullptr) {
  std::vector<PairScore> r;
  std::string err;
  const auto status = e.Score(s, c, &r, &err);
  if (st)
    *st = status;
  else if (status != Status::kOk) {
    std::printf("FAIL  Score: %s\n", err.c_str());
    std::exit(1);
  }
  return r;
}

struct G2qStats {
  std::size_t pairs{0}, packed_batches{0};
  double alone_max{0}, split_max{0}, after_cancel_max{0};
  bool after_cancel_bits{false};
};

// G2q and the cancellation checks on one loaded Q8 engine, at its full batch
// budget.
void RunG2q(Q8Engine& eng, const Set& s, Checks* g2q, Checks* cancel,
            G2qStats* st) {
  std::vector<std::size_t> pick;
  for (std::size_t i = 0; i < s.seqs.size() && pick.size() < 16; ++i)
    if (s.seqs[i].size() <= 1300)
      pick.push_back(i);
  Seqs sub;
  std::vector<std::size_t> lengths;
  for (auto i : pick) {
    sub.push_back(s.seqs[i]);
    lengths.push_back(s.seqs[i].size());
  }
  st->pairs = sub.size();
  if (sub.size() < 2) {
    g2q->Check(false, "at least two pairs of <= 1,300 tokens for the checks");
    return;
  }
  st->packed_batches =
      q8engine::PackBatches(lengths, static_cast<std::size_t>(eng.batch_tokens()))
          .size();
  const auto base = RunQ8(eng, sub);
  for (std::size_t i = 0; i < sub.size(); ++i) {
    const auto alone = RunQ8(eng, Seqs{sub[i]});
    st->alone_max = std::max(
        st->alone_max,
        std::fabs(static_cast<double>(alone[0].margin) - base[i].margin));
  }
  char buf[160];
  std::snprintf(buf, sizeof buf,
                "packed (%zu pairs, %zu device batches) vs alone: max "
                "|dmargin| %.6f <= %.3f",
                sub.size(), st->packed_batches, st->alone_max, kG2qLimit);
  g2q->Check(st->alone_max <= kG2qLimit, buf);
  for (std::size_t cut : {1u, 5u, 8u, 15u}) {
    if (cut >= sub.size())
      continue;
    Seqs a(sub.begin(), sub.begin() + static_cast<std::ptrdiff_t>(cut)),
        b(sub.begin() + static_cast<std::ptrdiff_t>(cut), sub.end());
    const auto ra = RunQ8(eng, a), rb = RunQ8(eng, b);
    for (std::size_t i = 0; i < a.size(); ++i)
      st->split_max = std::max(
          st->split_max,
          std::fabs(static_cast<double>(ra[i].margin) - base[i].margin));
    for (std::size_t i = 0; i < b.size(); ++i)
      st->split_max = std::max(
          st->split_max,
          std::fabs(static_cast<double>(rb[i].margin) - base[cut + i].margin));
  }
  std::snprintf(buf, sizeof buf,
                "request split in two at 1, 5, 8, 15: max |dmargin| %.6f <= "
                "%.3f",
                st->split_max, kG2qLimit);
  g2q->Check(st->split_max <= kG2qLimit, buf);

  int polls = 0;
  Status cst = Status::kOk;
  (void)RunQ8(eng, sub, [&] { return ++polls > 5; }, &cst);
  cancel->Check(cst == Status::kCancelled,
                "cancelled request reports kCancelled");
  const auto again = RunQ8(eng, sub);
  st->after_cancel_bits = true;
  for (std::size_t i = 0; i < sub.size(); ++i) {
    st->after_cancel_max = std::max(
        st->after_cancel_max,
        std::fabs(static_cast<double>(again[i].margin) - base[i].margin));
    st->after_cancel_bits =
        st->after_cancel_bits && Bits(again[i].margin) == Bits(base[i].margin);
  }
  std::snprintf(buf, sizeof buf,
                "request after a cancelled one: max |dmargin| %.6f <= %.3f "
                "(bits %s)",
                st->after_cancel_max, kG2qLimit,
                st->after_cancel_bits ? "identical" : "differ");
  cancel->Check(st->after_cancel_max <= kG2qLimit, buf);
}

std::string LoadJson(const Q8LoadReport& r) {
  return "{\"open_seconds\": " + Num(r.open_seconds) +
         ", \"read_seconds\": " + Num(r.read_seconds) +
         ", \"quantize_seconds\": " + Num(r.quantize_seconds) +
         ", \"upload_seconds\": " + Num(r.upload_seconds) +
         ", \"scratch_seconds\": " + Num(r.scratch_seconds) +
         ", \"warmup_seconds\": " + Num(r.warmup_seconds) +
         ", \"total_seconds\": " + Num(r.total_seconds) +
         ", \"weight_bytes\": " + std::to_string(r.weight_bytes) +
         ", \"scratch_bytes\": " + std::to_string(r.scratch_bytes) +
         ", \"attention_scratch_bytes\": " +
         std::to_string(r.attention_scratch_bytes) +
         ", \"batch_tokens\": " + std::to_string(r.batch_tokens) +
         ", \"quantize_threads\": " + std::to_string(r.quantize_threads) +
         ", \"managed_fallback\": " + (r.managed_fallback ? "true" : "false") +
         "}";
}

// The whole test with --weights q8_0: load, score, dump, G1, G1r, G2q,
// cancellation, report.
int MainQ8(const std::string& model, Set& s, std::size_t tokens, bool safe,
           bool g2, int layers, const std::string& report_path,
           const std::string& dump_path) {
  Q8EngineOptions opts;
  opts.layers = layers;
  std::string err;
  const auto t0 = std::chrono::steady_clock::now();
  auto eng = Q8Engine::Create(model, opts, &err);
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  if (!eng) {
    std::printf("FAIL  create: %s\n", err.c_str());
    return 1;
  }
  const Q8LoadReport& lr = eng->load_report();
  const std::size_t weight_bytes = eng->WeightBytes();
  const std::size_t plan_bytes = q8engine::WeightBytes(eng->config());
  std::printf(
      "loaded in %.1f s (open %.1f, read %.1f, quantize %.1f with %u threads, "
      "upload %.1f, scratch %.1f, warm-up %.1f); weight bytes %zu (Q8_0 plan "
      "%zu: %s), scratch bytes %zu for %zu tokens%s\n",
      load_s, lr.open_seconds, lr.read_seconds, lr.quantize_seconds,
      lr.quantize_threads, lr.upload_seconds, lr.scratch_seconds,
      lr.warmup_seconds, weight_bytes, plan_bytes,
      weight_bytes == plan_bytes ? "equal" : "DIFFERENT", lr.scratch_bytes,
      lr.batch_tokens, lr.managed_fallback ? " (managed-memory fallback)" : "");

  if (safe)  // one pair per forward
    eng->SetBatchTokens(1);
  const auto t1 = std::chrono::steady_clock::now();
  if (eng->Score(s.seqs, nullptr, &s.res, &err) != Status::kOk) {
    std::printf("FAIL  score %s: %s\n", s.name.c_str(), err.c_str());
    return 1;
  }
  const double score_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t1)
          .count();
  eng->SetBatchTokens(static_cast<int>(lr.batch_tokens));
  const std::size_t device_bytes = eng->DeviceBytes();
  std::printf("scored %zu pairs (%zu tokens) in %.2f s, %.0f tok/s (q8_0, %s); "
              "device bytes %zu\n",
              s.ids.size(), tokens, score_s,
              static_cast<double>(tokens) / score_s,
              safe ? "safe: one pair per forward" : "default batching",
              device_bytes);
  if (!dump_path.empty())
    WriteDump(dump_path, s);

  Checks g1c{"G1", {}, {}}, g1rc{"G1r", {}, {}}, g2qc{"G2q", {}, {}},
      cancelc{"CANCEL", {}, {}};
  Stats g1s, g1rs;
  G2qStats g2qs;
  const bool bisect = layers > 0;
  if (bisect) {
    std::printf("N/A  --layers %d: a partial forward; no gate applies\n",
                layers);
  } else {
    g1s = Evaluate(s, kG1, &g1c);
    g1rs = Evaluate(s, kG1r, &g1rc);
    if (g2) {
      RunG2q(*eng, s, &g2qc, &cancelc, &g2qs);
    } else {
      g2qc.NotApplicable("every G2q check", "--no-g2");
      cancelc.NotApplicable("the cancellation checks", "--no-g2");
    }
  }
  const bool g1_pass = !bisect && g1c.Pass();
  const bool g1r_pass = !bisect && g1rc.Pass();
  const bool g2q_pass = !bisect && g2 && g2qc.Pass();
  const bool cancel_pass = !bisect && g2 && cancelc.Pass();

  if (!report_path.empty()) {
    std::ofstream o(report_path);
    o << "{\n\"set\": " << JsonStr(s.name) << ",\n\"weights\": \"q8_0\""
      << ",\n\"mode\": " << JsonStr(safe ? "safe" : "default")
      << ",\n\"layers\": " << layers
      << ",\n\"shape\": " << JsonStr(shape::kModelName)
      << ",\n\"pairs_listed\": " << s.pairs_listed
      << ",\n\"pairs_scored\": " << s.ids.size()
      << ",\n\"tokens\": " << tokens << ",\n\"load_seconds\": " << Num(load_s)
      << ",\n\"load\": " << LoadJson(lr)
      << ",\n\"score_seconds\": " << Num(score_s)
      << ",\n\"tokens_per_second\": "
      << Num(static_cast<double>(tokens) / score_s)
      << ",\n\"device_bytes\": " << device_bytes
      << ",\n\"weight_bytes\": " << weight_bytes
      << ",\n\"weight_bytes_plan\": " << plan_bytes
      << ",\n\"scratch_bytes\": " << lr.scratch_bytes;
    if (!bisect) {
      o << ",\n\"g1\": " << g1c.Json() << ", " << StatsJson(g1s) << "}"
        << ",\n\"g1r\": " << g1rc.Json() << ", " << StatsJson(g1rs) << "}"
        << ",\n\"g2q\": " << g2qc.Json() << ", \"run\": "
        << (g2 ? "true" : "false") << ", \"limit\": " << Num(kG2qLimit)
        << ", \"pairs\": " << g2qs.pairs
        << ", \"packed_batches\": " << g2qs.packed_batches
        << ", \"alone_max\": " << Num(g2qs.alone_max)
        << ", \"split_max\": " << Num(g2qs.split_max) << "}"
        << ",\n\"cancel\": " << cancelc.Json() << ", \"run\": "
        << (g2 ? "true" : "false")
        << ", \"after_cancel_max\": " << Num(g2qs.after_cancel_max)
        << ", \"after_cancel_bits_identical\": "
        << (g2qs.after_cancel_bits ? "true" : "false") << "}";
    }
    WritePairs(o, s);
  }
  if (bisect) {
    std::printf("RESULT engine_test BISECT weights=q8_0 layers=%d pairs=%zu\n",
                layers, s.ids.size());
    return 0;
  }
  const bool pass = g1_pass && (!g2 || (g2q_pass && cancel_pass));
  std::printf(
      "RESULT engine_test %s G1=%s G1r=%s G2q=%s CANCEL=%s weights=q8_0 "
      "mode=%s pairs=%zu\n",
      pass ? "PASS" : "FAIL", g1_pass ? "PASS" : "FAIL",
      g1r_pass ? "PASS" : "FAIL",
      g2 ? (g2q_pass ? "PASS" : "FAIL") : "NOT-RUN",
      g2 ? (cancel_pass ? "PASS" : "FAIL") : "NOT-RUN",
      safe ? "safe" : "default", s.ids.size());
  return pass ? 0 : 1;
}

void Usage(const char* argv0, FILE* to) {
  std::fprintf(to,
               "usage: %s [--model DIR] [--set NAME] [--goldens DIR] "
               "[--weights q8_0|bf16] [--safe] [--no-g2] [--report PATH] "
               "[--dump PATH] [--layers N]\n"
               "  --weights bf16 (default): the BF16 engine, gates G1, G1r, "
               "G2\n"
               "  --weights q8_0: the Q8_0 engine (linears quantized at "
               "load), gates G1, G1r, G2q (packed vs alone and split "
               "requests, max |dmargin| <= 0.002) and cancellation\n",
               argv0);
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, set_name = "r8b", report_path, dump_path;
  std::string goldens = QWEN3_RERANKER_8B_GOLDENS_DIR;
  std::string weights = "bf16";
  bool safe = false, g2 = true;
  int layers = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s needs a value\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--model")
      model = next();
    else if (a == "--set")
      set_name = next();
    else if (a == "--goldens")
      goldens = next();
    else if (a == "--safe")
      safe = true;
    else if (a == "--no-g2")
      g2 = false;
    else if (a == "--report")
      report_path = next();
    else if (a == "--dump")
      dump_path = next();
    else if (a == "--layers")
      layers = std::atoi(next().c_str());
    else if (a == "--weights")
      weights = next();
    else if (a == "--help" || a == "-h") {
      Usage(argv[0], stdout);
      return 0;
    } else {
      Usage(argv[0], stderr);
      return 2;
    }
  }
  if (weights != "bf16" && weights != "q8_0") {
    std::fprintf(stderr, "--weights takes q8_0 or bf16, not %s\n",
                 weights.c_str());
    Usage(argv[0], stderr);
    return 2;
  }
  if (model.empty()) {
    if (const char* env = std::getenv("QWEN3_RERANKER_8B_MODEL");
        env != nullptr && env[0] != '\0') {
      model = env;
    } else {
      std::printf(
          "SKIP: pass --model DIR or set QWEN3_RERANKER_8B_MODEL to the "
          "Qwen3-Reranker-8B directory\n");
      return 77;
    }
  }
  {
    std::error_code ec;
    if (!std::filesystem::is_directory(model, ec)) {
      std::printf("SKIP: model directory %s is absent\n", model.c_str());
      return 77;
    }
  }
  Set s;
  s.name = set_name;
  std::string why;
  if (const int rc = LoadSet(goldens + "/" + set_name, &s, &why); rc != 0) {
    std::printf("%s: %s\n", rc == 77 ? "SKIP" : "FAIL", why.c_str());
    return rc;
  }
  std::size_t tokens = 0;
  for (const auto& q : s.seqs)
    tokens += q.size();
  std::printf("set %s: %zu pairs listed, %zu with ids and a reference, %zu "
              "tokens; weights %s\n",
              set_name.c_str(), s.pairs_listed, s.ids.size(), tokens,
              weights.c_str());
  if (weights == "q8_0")
    return MainQ8(model, s, tokens, safe, g2, layers, report_path, dump_path);

  EngineOptions opts;
  std::string err;
  const auto t0 = std::chrono::steady_clock::now();
  auto eng = Engine::Create(model, opts, &err);
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  if (!eng) {
    std::printf("FAIL  create: %s\n", err.c_str());
    return 1;
  }
  const std::size_t weight_bytes = eng->WeightBytes();
  std::printf("loaded in %.1f s; weight bytes %zu (shape table %zu: %s)\n",
              load_s, weight_bytes, shape::weights::kTotalBytes,
              weight_bytes == shape::weights::kTotalBytes ? "equal"
                                                          : "DIFFERENT");

  EngineOptions score_opts;
  if (safe) {  // one pair per forward, no trim (and no shared prefix below)
    score_opts.max_batch_tokens = 1;
    score_opts.last_layer_trim = false;
  }
  score_opts.layers = layers;
  eng->SetOptions(score_opts);
  const auto t1 = std::chrono::steady_clock::now();
  if (eng->Score(s.seqs, nullptr, &s.res, &err) != Status::kOk) {
    std::printf("FAIL  score %s: %s\n", set_name.c_str(), err.c_str());
    return 1;
  }
  const double score_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t1)
          .count();
  const std::size_t device_bytes = eng->DeviceBytes();
  std::printf("scored %zu pairs (%zu tokens) in %.2f s, %.0f tok/s (%s); "
              "device bytes %zu\n",
              s.ids.size(), tokens, score_s,
              static_cast<double>(tokens) / score_s,
              safe ? "safe: one pair per forward, no trim" : "default options",
              device_bytes);

  if (!dump_path.empty())  // compare_ref.py / bench format
    WriteDump(dump_path, s);

  Checks g1c{"G1", {}, {}}, g1rc{"G1r", {}, {}}, g2c{"G2", {}, {}};
  Stats g1s, g1rs;
  const bool bisect = layers > 0;
  if (bisect) {
    std::printf("N/A  --layers %d: a partial forward; no gate applies\n",
                layers);
  } else {
    g1s = Evaluate(s, kG1, &g1c);
    g1rs = Evaluate(s, kG1r, &g1rc);
    if (g2)
      g2c = RunG2(*eng, s);
    else
      g2c.NotApplicable("every G2 check", "--no-g2");
  }
  const bool g1_pass = !bisect && g1c.Pass();
  const bool g1r_pass = !bisect && g1rc.Pass();
  const bool g2_pass = !bisect && g2 && g2c.Pass();

  if (!report_path.empty()) {
    std::ofstream o(report_path);
    o << "{\n\"set\": " << JsonStr(set_name) << ",\n\"weights\": \"bf16\""
      << ",\n\"mode\": " << JsonStr(safe ? "safe" : "default")
      << ",\n\"layers\": " << layers
      << ",\n\"shape\": " << JsonStr(shape::kModelName)
      << ",\n\"pairs_listed\": " << s.pairs_listed
      << ",\n\"pairs_scored\": " << s.ids.size()
      << ",\n\"tokens\": " << tokens << ",\n\"load_seconds\": " << Num(load_s)
      << ",\n\"score_seconds\": " << Num(score_s)
      << ",\n\"tokens_per_second\": "
      << Num(static_cast<double>(tokens) / score_s)
      << ",\n\"device_bytes\": " << device_bytes
      << ",\n\"weight_bytes\": " << weight_bytes
      << ",\n\"weight_bytes_shape_table\": " << shape::weights::kTotalBytes;
    if (!bisect) {
      o << ",\n\"g1\": " << g1c.Json() << ", " << StatsJson(g1s) << "}"
        << ",\n\"g1r\": " << g1rc.Json() << ", " << StatsJson(g1rs) << "}"
        << ",\n\"g2\": " << g2c.Json() << ", \"run\": "
        << (g2 ? "true" : "false") << "}";
    }
    WritePairs(o, s);
  }
  if (bisect) {
    std::printf("RESULT engine_test BISECT layers=%d pairs=%zu\n", layers,
                s.ids.size());
    return 0;
  }
  std::printf("RESULT engine_test %s G1=%s G1r=%s G2=%s mode=%s pairs=%zu\n",
              g1_pass && g2_pass ? "PASS" : "FAIL", g1_pass ? "PASS" : "FAIL",
              g1r_pass ? "PASS" : "FAIL",
              g2 ? (g2_pass ? "PASS" : "FAIL") : "NOT-RUN",
              safe ? "safe" : "default", s.ids.size());
  return g1_pass && (g2_pass || !g2) ? 0 : 1;
}
