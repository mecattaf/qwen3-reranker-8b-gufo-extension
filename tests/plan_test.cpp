// CPU test of the engine's host-side plan (no GPU, no weights needed):
//
//  1. Head split (src/head_split.hpp): the stored head order is a bijection,
//     every stored head reads the kv head of its model head (h / 4 at the 8B
//     shape) in both passes, pass A holds the heads with h % 4 < 2, the 0.6B
//     grouping is the identity, unsupported groupings are refused, and the
//     stacked qkv layout agrees with the compiled shape (src/hip/shape.hpp).
//  2. A small fp32 grouped attention (32 query heads over 8 kv heads, head_dim
//     128, qk-norm and RoPE, causal, random values) equals the engine's form:
//     the stacked qkv weight (StackQkv), one GEMM per pass, two 16-over-8
//     attention passes (local head j reads kv head j / 2) and the O projection
//     with permuted columns, to 1e-5. The 0.6B grouping (one pass) too.
//  3. src/weights_index.{hpp,cpp} on synthetic checkpoints: sharded and single
//     file, byte ranges, reads, and every refusal.
//  4. The device-memory table of the compiled shape: the shape header's weight
//     total equals the total derived from the tensor list and the row pitches;
//     the scratch at the default budgets is printed.
//  5. With QWEN3_RERANKER_8B_MODEL set: every tensor of the real checkpoint
//     resolves from the shard headers (headers only, no tensor data) with its
//     expected shape and BF16, 399 tensors in 5 shards; else reported skipped.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "src/config.hpp"
#include "src/head_split.hpp"
#include "src/hip/shape.hpp"
#include "src/weights_index.hpp"

using namespace gufo::models::qwen3_reranker_8b;
namespace fs = std::filesystem;
namespace hs = head_split;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}
template<class F>
bool Throws(F f) {
  try {
    f();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

// ---- 1. permutation ---------------------------------------------------------
void CheckPermutation(int heads, int kv, const char* label) {
  const int group = heads / kv;
  const std::vector<int> order = hs::Order(heads, kv);
  std::vector<int> sorted = order;
  std::sort(sorted.begin(), sorted.end());
  std::vector<int> iota(static_cast<std::size_t>(heads));
  std::iota(iota.begin(), iota.end(), 0);
  Expect(sorted == iota, std::string(label) + ": stored order is a bijection");
  bool inverse = true, kv_ok = true, halves = true;
  for (int n = 0; n < heads; ++n) {
    const int h = hs::SourceHead(n, heads, kv);
    inverse &= hs::StoredHead(h, heads, kv) == n;
    inverse &= hs::SourceHead(hs::StoredHead(n, heads, kv), heads, kv) == n;
    kv_ok &= hs::PassKvHead(n) == h / group;
    // pass s holds the heads of rank 2s and 2s + 1 in their group
    halves &= (h % group) / 2 == n / hs::kPassHeads;
  }
  Expect(inverse, std::string(label) + ": StoredHead inverts SourceHead");
  Expect(kv_ok, std::string(label) +
                    ": every stored head reads its model head's kv head (h / " +
                    std::to_string(group) + ") in every pass");
  Expect(halves, std::string(label) +
                     ": pass s holds the heads with (h % group) / 2 == s");
  Expect(hs::Passes(heads, kv) == heads / 16,
         std::string(label) + ": " + std::to_string(heads / 16) + " pass(es)");
}

// ---- 2. attention equivalence -----------------------------------------------
using Mat = std::vector<float>;  // row-major

Mat Random(std::size_t n, float scale, std::mt19937& rng) {
  std::uniform_real_distribution<float> u(-scale, scale);
  Mat m(n);
  for (auto& v : m)
    v = u(rng);
  return m;
}
// y[t][r] = sum_c x[t][c] * w[r][c]  (rows r0 .. r0 + n of w)
Mat MatMulT(const Mat& x, std::size_t T, std::size_t C, const Mat& w,
            std::size_t r0, std::size_t n) {
  Mat y(T * n);
  for (std::size_t t = 0; t < T; ++t)
    for (std::size_t r = 0; r < n; ++r) {
      double a = 0;
      for (std::size_t c = 0; c < C; ++c)
        a += static_cast<double>(x[t * C + c]) * w[(r0 + r) * C + c];
      y[t * n + r] = static_cast<float>(a);
    }
  return y;
}
// qk-norm + NeoX RoPE of one head of D values at position pos.
void NormRope(float* x, const Mat& nw, int pos, int D) {
  double ss = 0;
  for (int d = 0; d < D; ++d)
    ss += static_cast<double>(x[d]) * x[d];
  const double inv = 1.0 / std::sqrt(ss / D + 1e-6);
  std::vector<double> y(static_cast<std::size_t>(D));
  for (int d = 0; d < D; ++d)
    y[static_cast<std::size_t>(d)] = x[d] * inv * nw[static_cast<std::size_t>(d)];
  for (int i = 0; i < D / 2; ++i) {
    const double a = pos * std::pow(1e6, -2.0 * i / D);
    const double c = std::cos(a), s = std::sin(a);
    const double y0 = y[static_cast<std::size_t>(i)],
                 y1 = y[static_cast<std::size_t>(i + D / 2)];
    x[i] = static_cast<float>(y0 * c - y1 * s);
    x[i + D / 2] = static_cast<float>(y1 * c + y0 * s);
  }
}
// Causal attention of one query head over one kv head: q, k, v with row
// pitches (elements), D values each from the given column offsets.
void AttendHead(const float* q, std::size_t ldq, const float* k,
                const float* v, std::size_t ldkv, float* out, std::size_t ldo,
                std::size_t T, int D) {
  for (std::size_t i = 0; i < T; ++i) {
    std::vector<double> s(i + 1);
    double mx = -1e300;
    for (std::size_t j = 0; j <= i; ++j) {
      double a = 0;
      for (int d = 0; d < D; ++d)
        a += static_cast<double>(q[i * ldq + static_cast<std::size_t>(d)]) *
             k[j * ldkv + static_cast<std::size_t>(d)];
      s[j] = a / std::sqrt(static_cast<double>(D));
      mx = std::max(mx, s[j]);
    }
    double sum = 0;
    for (auto& e : s)
      sum += (e = std::exp(e - mx));
    for (int d = 0; d < D; ++d) {
      double a = 0;
      for (std::size_t j = 0; j <= i; ++j)
        a += s[j] * v[j * ldkv + static_cast<std::size_t>(d)];
      out[i * ldo + static_cast<std::size_t>(d)] = static_cast<float>(a / sum);
    }
  }
}

// The model's grouped attention against the engine's stacked, two-pass form.
// Returns the largest |difference| of the O-projection outputs.
double AttentionEquivalence(int heads, int kv, int D, std::size_t T,
                            std::size_t C, unsigned seed, bool check_shape) {
  std::mt19937 rng(seed);
  const std::size_t QW = static_cast<std::size_t>(heads) * D,
                    KW = static_cast<std::size_t>(kv) * D;
  const int group = heads / kv;
  const Mat x = Random(T * C, 1.0F, rng), wq = Random(QW * C, 0.2F, rng),
            wk = Random(KW * C, 0.2F, rng), wv = Random(KW * C, 0.2F, rng),
            wo = Random(C * QW, 0.05F, rng),
            qn = Random(static_cast<std::size_t>(D), 1.0F, rng),
            kn = Random(static_cast<std::size_t>(D), 1.0F, rng);
  std::vector<int> pos(T);
  std::iota(pos.begin(), pos.end(), 3);  // positions need not start at 0

  // Model order.
  Mat q = MatMulT(x, T, C, wq, 0, QW), k = MatMulT(x, T, C, wk, 0, KW),
      v = MatMulT(x, T, C, wv, 0, KW);
  for (std::size_t t = 0; t < T; ++t) {
    for (int h = 0; h < heads; ++h)
      NormRope(&q[t * QW + static_cast<std::size_t>(h) * D], qn, pos[t], D);
    for (int g = 0; g < kv; ++g)
      NormRope(&k[t * KW + static_cast<std::size_t>(g) * D], kn, pos[t], D);
  }
  Mat ctx(T * QW);
  for (int h = 0; h < heads; ++h) {
    const std::size_t g = static_cast<std::size_t>(h / group);
    AttendHead(&q[static_cast<std::size_t>(h) * D], QW, &k[g * D], &v[g * D],
               KW, &ctx[static_cast<std::size_t>(h) * D], QW, T, D);
  }
  const Mat out = MatMulT(ctx, T, QW, wo, 0, C);

  // Engine form: stacked qkv rows, O columns in stored order.
  const std::size_t rows = QW + 2 * KW;
  Mat stacked(rows * C), wo_p(C * QW);
  hs::StackQkv(reinterpret_cast<const char*>(wq.data()),
               reinterpret_cast<const char*>(wk.data()),
               reinterpret_cast<const char*>(wv.data()),
               reinterpret_cast<char*>(stacked.data()), heads, kv, D, C, 4);
  hs::PermuteColumnBlocks(reinterpret_cast<const char*>(wo.data()),
                          reinterpret_cast<char*>(wo_p.data()), C,
                          hs::Order(heads, kv), static_cast<std::size_t>(D),
                          4);
  const int passes = hs::Passes(heads, kv);
  const int pass_w = hs::kPassHeads * D, kv_w = kv * D;
  if (check_shape) {
    bool same = shape::kPasses == passes && shape::kPassWidth == pass_w &&
                shape::kKvWidth == kv_w &&
                shape::kQkvRows == static_cast<int>(rows) &&
                shape::kPass0Rows == pass_w + 2 * kv_w;
    for (int s = 0; s < passes; ++s)
      same = same && shape::QPassRow(s) == hs::QPassRow(s, pass_w, kv_w);
    Expect(same, "the stacked layout of head_split matches shape.hpp "
                 "(QPassRow, pass-0 rows, qkv rows)");
  }
  Mat kk(T * KW), vv(T * KW), ctx2(T * QW);
  for (int s = 0; s < passes; ++s) {
    // One GEMM per pass over its rows: pass 0 [16 Q | K | V], later 16 Q.
    const std::size_t r0 = static_cast<std::size_t>(hs::QPassRow(s, pass_w, kv_w));
    const std::size_t n = s == 0 ? static_cast<std::size_t>(pass_w) + 2 * KW
                                 : static_cast<std::size_t>(pass_w);
    Mat y = MatMulT(x, T, C, stacked, r0, n);
    // Tiles of D features: 0..15 Q, then (pass 0) kv K heads, kv V heads.
    Mat qp(T * static_cast<std::size_t>(pass_w));
    for (std::size_t t = 0; t < T; ++t) {
      for (std::size_t f = 0; f < static_cast<std::size_t>(pass_w); ++f)
        qp[t * static_cast<std::size_t>(pass_w) + f] = y[t * n + f];
      for (int j = 0; j < hs::kPassHeads; ++j)
        NormRope(&qp[t * static_cast<std::size_t>(pass_w) +
                     static_cast<std::size_t>(j) * D],
                 qn, pos[t], D);
      if (s == 0) {
        for (std::size_t f = 0; f < KW; ++f) {
          kk[t * KW + f] = y[t * n + static_cast<std::size_t>(pass_w) + f];
          vv[t * KW + f] = y[t * n + static_cast<std::size_t>(pass_w) + KW + f];
        }
        for (int g = 0; g < kv; ++g)
          NormRope(&kk[t * KW + static_cast<std::size_t>(g) * D], kn, pos[t],
                   D);
      }
    }
    // The kernel's pass: local head j reads kv head j / 2; context of the
    // pass at columns s * pass_w.
    for (int j = 0; j < hs::kPassHeads; ++j) {
      const std::size_t g = static_cast<std::size_t>(j / 2);
      AttendHead(&qp[static_cast<std::size_t>(j) * D],
                 static_cast<std::size_t>(pass_w), &kk[g * D], &vv[g * D], KW,
                 &ctx2[static_cast<std::size_t>(s) * pass_w +
                       static_cast<std::size_t>(j) * D],
                 QW, T, D);
    }
  }
  // The context columns are the model's heads in stored order.
  double ctx_diff = 0;
  const std::vector<int> order = hs::Order(heads, kv);
  for (std::size_t t = 0; t < T; ++t)
    for (int n = 0; n < heads; ++n)
      for (int d = 0; d < D; ++d)
        ctx_diff = std::max(
            ctx_diff,
            static_cast<double>(std::fabs(
                ctx2[t * QW + static_cast<std::size_t>(n) * D +
                     static_cast<std::size_t>(d)] -
                ctx[t * QW +
                    static_cast<std::size_t>(order[static_cast<std::size_t>(n)]) *
                        D +
                    static_cast<std::size_t>(d)])));
  const Mat out2 = MatMulT(ctx2, T, QW, wo_p, 0, C);
  double diff = 0, mag = 0;
  for (std::size_t i = 0; i < out.size(); ++i) {
    diff = std::max(diff, static_cast<double>(std::fabs(out[i] - out2[i])));
    mag = std::max(mag, static_cast<double>(std::fabs(out[i])));
  }
  std::printf("      %d over %d heads, D %d, %zu tokens: max |ctx diff| %.3g, "
              "max |out diff| %.3g (max |out| %.3g)\n",
              heads, kv, D, T, ctx_diff, diff, mag);
  Expect(ctx_diff <= 1e-5,
         "stored context column block n == model head order[n]");
  return diff;
}

// ---- 3. synthetic safetensors -----------------------------------------------
struct FakeTensor {
  std::string name, dtype;
  std::vector<std::uint64_t> shape;
  std::vector<unsigned char> bytes;
};
FakeTensor Fake(const std::string& name, std::vector<std::uint64_t> shape,
                const std::string& dtype = "BF16") {
  FakeTensor t{name, dtype, std::move(shape), {}};
  std::size_t n = dtype == "F32" ? 4 : 2;
  for (auto d : t.shape)
    n *= d;
  t.bytes.resize(n);
  for (std::size_t i = 0; i < n; ++i)
    t.bytes[i] = static_cast<unsigned char>((std::hash<std::string>{}(name) +
                                             i * 31) & 0xff);
  return t;
}
void WriteSafetensors(const fs::path& p, const std::vector<FakeTensor>& ts) {
  std::string h = "{";
  std::uint64_t off = 0;
  for (std::size_t i = 0; i < ts.size(); ++i) {
    std::string sh;
    for (std::size_t d = 0; d < ts[i].shape.size(); ++d)
      sh += (d ? "," : "") + std::to_string(ts[i].shape[d]);
    h += (i ? "," : "") + std::string("\"") + ts[i].name + "\":{\"dtype\":\"" +
         ts[i].dtype + "\",\"shape\":[" + sh + "],\"data_offsets\":[" +
         std::to_string(off) + "," + std::to_string(off + ts[i].bytes.size()) +
         "]}";
    off += ts[i].bytes.size();
  }
  h += "}";
  while (h.size() % 8)
    h += ' ';
  std::ofstream f(p, std::ios::binary);
  const std::uint64_t n = h.size();
  unsigned char len[8];
  for (int i = 0; i < 8; ++i)
    len[i] = static_cast<unsigned char>((n >> (8 * i)) & 0xff);
  f.write(reinterpret_cast<const char*>(len), 8);
  f << h;
  for (const auto& t : ts)
    f.write(reinterpret_cast<const char*>(t.bytes.data()),
            static_cast<std::streamsize>(t.bytes.size()));
}
void WriteIndex(const fs::path& dir,
                const std::vector<std::pair<std::string, std::string>>& map) {
  std::string j = "{\"metadata\":{\"total_size\":0},\"weight_map\":{";
  for (std::size_t i = 0; i < map.size(); ++i)
    j += (i ? "," : "") + std::string("\"") + map[i].first + "\":\"" +
         map[i].second + "\"";
  j += "}}";
  std::ofstream(dir / "model.safetensors.index.json", std::ios::binary) << j;
}

void CheckWeightsIndex(const fs::path& base) {
  const FakeTensor a = Fake("a", {2, 3}), b = Fake("b", {4}),
                   c = Fake("c", {2}, "F32"), d = Fake("d", {3, 2});
  const fs::path ok = base / "sharded";
  fs::create_directories(ok);
  WriteSafetensors(ok / "s-1.safetensors", {a, b});
  WriteSafetensors(ok / "s-2.safetensors", {c, d});
  WriteIndex(ok, {{"a", "s-1.safetensors"},
                  {"b", "s-1.safetensors"},
                  {"c", "s-2.safetensors"},
                  {"d", "s-2.safetensors"}});
  bool opened = false;
  try {
    const WeightsIndex idx = WeightsIndex::Open(ok.string());
    opened = true;
    Expect(idx.sharded() && idx.files().size() == 2 &&
               idx.tensors().size() == 4,
           "sharded: 2 files, 4 tensors");
    const TensorEntry* e = idx.Find("d");
    Expect(e != nullptr && fs::path(e->file).filename() == "s-2.safetensors" &&
               e->shape == std::vector<std::uint64_t>{3, 2} &&
               e->end - e->begin == 12,
           "sharded: d resolves to s-2 with shape [3, 2] and 12 bytes");
    Expect(idx.Find("zz") == nullptr, "an absent tensor is not found");
    TensorReader r(idx);
    std::vector<char> buf;
    r.ReadBf16("a", {2, 3}, &buf);
    Expect(buf.size() == a.bytes.size() &&
               std::memcmp(buf.data(), a.bytes.data(), buf.size()) == 0,
           "read a: the bytes of the file");
    r.ReadBf16("d", {3, 2}, &buf);
    Expect(std::memcmp(buf.data(), d.bytes.data(), buf.size()) == 0,
           "read d from the second shard: the bytes of the file");
    char part[4];
    r.ReadRange("d", 6, 4, part);
    Expect(std::memcmp(part, d.bytes.data() + 6, 4) == 0,
           "read range: 4 bytes at offset 6 of d");
    Expect(Throws([&] { r.ReadBf16("a", {3, 2}, &buf); }),
           "refuses a tensor of an unexpected shape");
    Expect(Throws([&] { r.ReadBf16("c", {2}, &buf); }),
           "refuses a tensor that is not BF16");
    Expect(Throws([&] { r.ReadBf16("zz", {1}, &buf); }),
           "refuses a missing tensor");
    Expect(Throws([&] { r.ReadRange("d", 10, 4, part); }),
           "refuses a range past the tensor");
  } catch (const std::exception& ex) {
    std::printf("      %s\n", ex.what());
  }
  Expect(opened, "a valid sharded checkpoint opens");

  auto refused = [&](const char* name, auto&& make) {
    const fs::path dir = base / name;
    fs::create_directories(dir);
    make(dir);
    std::string what;
    try {
      (void)WeightsIndex::Open(dir.string());
    } catch (const std::exception& ex) {
      what = ex.what();
    }
    Expect(!what.empty(), std::string("refuses: ") + name +
                              (what.empty() ? "" : " (" + what + ")"));
  };
  refused("index names a tensor its shard lacks", [&](const fs::path& dir) {
    WriteSafetensors(dir / "s-1.safetensors", {a});
    WriteIndex(dir, {{"a", "s-1.safetensors"}, {"e", "s-1.safetensors"}});
  });
  refused("index places a tensor in the wrong shard", [&](const fs::path& dir) {
    WriteSafetensors(dir / "s-1.safetensors", {a});
    WriteSafetensors(dir / "s-2.safetensors", {b});
    WriteIndex(dir, {{"a", "s-2.safetensors"}, {"b", "s-2.safetensors"}});
  });
  refused("a shard holds a tensor the index does not name",
          [&](const fs::path& dir) {
            WriteSafetensors(dir / "s-1.safetensors", {a, b});
            WriteIndex(dir, {{"a", "s-1.safetensors"}});
          });
  refused("a tensor in two shards", [&](const fs::path& dir) {
    WriteSafetensors(dir / "s-1.safetensors", {a});
    WriteSafetensors(dir / "s-2.safetensors", {a, b});
    WriteIndex(dir, {{"a", "s-1.safetensors"}, {"b", "s-2.safetensors"}});
  });
  refused("a shard name that is not a plain file name",
          [&](const fs::path& dir) {
            WriteSafetensors(dir / "s-1.safetensors", {a});
            WriteIndex(dir, {{"a", "../s-1.safetensors"}});
          });
  refused("a missing shard", [&](const fs::path& dir) {
    WriteSafetensors(dir / "s-1.safetensors", {a});
    WriteIndex(dir, {{"a", "s-1.safetensors"}, {"b", "s-9.safetensors"}});
  });
  refused("a directory without weights", [&](const fs::path&) {});

  // Single file (the in-tree layout, the 0.6B regression build).
  const fs::path single = base / "single";
  fs::create_directories(single);
  WriteSafetensors(single / "model.safetensors", {a, d});
  try {
    const WeightsIndex idx = WeightsIndex::Open(single.string());
    Expect(!idx.sharded() && idx.tensors().size() == 2 &&
               idx.Find("a") != nullptr,
           "single model.safetensors without an index opens");
  } catch (const std::exception& ex) {
    Expect(false, std::string("single file opens: ") + ex.what());
  }

  // A whole tiny Qwen3 checkpoint against ExpectedTensors / CheckTensors.
  ModelConfig tiny;
  tiny.layers = 2;
  tiny.hidden = 8;
  tiny.heads = 4;
  tiny.kv_heads = 2;
  tiny.head_dim = 4;
  tiny.inter = 16;
  tiny.vocab = 12;
  tiny.tied = false;
  const auto expected = ExpectedTensors(tiny);
  Expect(expected.size() == 2 * 11 + 3,
         "ExpectedTensors: 11 per layer plus embedding, norm and lm_head");
  std::vector<FakeTensor> s1, s2;
  std::vector<std::pair<std::string, std::string>> map;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    auto& dst = i % 2 ? s2 : s1;
    dst.push_back(Fake(expected[i].first, expected[i].second));
    map.emplace_back(expected[i].first, i % 2 ? "m-2.safetensors"
                                              : "m-1.safetensors");
  }
  const fs::path tq = base / "tiny-qwen3";
  fs::create_directories(tq);
  WriteSafetensors(tq / "m-1.safetensors", s1);
  WriteSafetensors(tq / "m-2.safetensors", s2);
  WriteIndex(tq, map);
  try {
    const WeightsIndex idx = WeightsIndex::Open(tq.string());
    Expect(CheckTensors(idx, tiny).empty(),
           "a complete tiny checkpoint passes CheckTensors");
    ModelConfig wrong = tiny;
    wrong.inter = 24;
    const std::string why = CheckTensors(idx, wrong);
    Expect(why.find("unexpected shape") != std::string::npos,
           "a shape mismatch is named (" + why + ")");
    ModelConfig deeper = tiny;
    deeper.layers = 3;
    Expect(CheckTensors(idx, deeper).find("missing tensor") == 0,
           "a missing layer is named");
  } catch (const std::exception& ex) {
    Expect(false, std::string("tiny checkpoint opens: ") + ex.what());
  }
}

// ---- 4. device memory table --------------------------------------------------
std::string GiB(double b) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.3f GiB", b / (1024.0 * 1024 * 1024));
  return buf;
}
void MemoryTable() {
  ModelConfig c;  // the compiled shape
  c.layers = shape::kLayers;
  c.hidden = shape::kHidden;
  c.heads = shape::kHeads;
  c.kv_heads = shape::kKvHeads;
  c.head_dim = shape::kHeadDim;
  c.inter = shape::kInter;
  c.vocab = shape::kVocab;
  c.tied = shape::kTiedHead;
  // Independent derivation from the tensor list: a 2-D weight inside a layer
  // is uploaded at row pitch cols + 64, the embedding densely, lm_head as two
  // rows, a vector densely; plus the RoPE table.
  std::size_t derived = 0, pad = 0;
  for (const auto& [name, sh] : ExpectedTensors(c)) {
    if (name == "lm_head.weight")
      derived += 2 * sh[1] * 2;
    else if (name == "model.embed_tokens.weight" || sh.size() == 1)
      derived += (sh.size() == 1 ? sh[0] : sh[0] * sh[1]) * 2;
    else {
      derived += sh[0] * (sh[1] + 64) * 2;
      pad += sh[0] * 64 * 2;
    }
  }
  derived += static_cast<std::size_t>(c.head_dim) / 2 * 4;
  Expect(derived == shape::weights::kTotalBytes,
         "weight bytes of the shape table (" +
             std::to_string(shape::weights::kTotalBytes) +
             ") == the total derived from the tensor list (" +
             std::to_string(derived) + ")");
  Expect(pad == shape::kLayers * shape::weights::kLayerPadBytes,
         "pitch padding of the shape table == derived");

  namespace w = shape::weights;
  namespace s = shape::scratch;
  const std::size_t T = shape::kDefaultBatchTokens;
  const std::size_t P = 40;  // one 40-document query
  const std::size_t nkt = shape::kDefaultKvSlots / 16;
  const std::size_t ntiles = T / 16 + 4 * P + 2;  // bound: two partial and two
                                                  // pad tiles per pair
  struct Row {
    const char* what;
    double bytes;
  };
  const Row rows[] = {
      {"layer weights (36 x qkv, O, gate/up, down, norms; incl. padding)",
       static_cast<double>(shape::kLayers * w::kLayerBytes)},
      {"  of which row-pitch padding (64 elements per row)",
       static_cast<double>(shape::kLayers * w::kLayerPadBytes)},
      {"embedding (bf16, dense)", static_cast<double>(w::kEmbedBytes)},
      {"final norm + lm_head yes/no rows + RoPE table",
       static_cast<double>(w::kFinalNormBytes + w::kHeadRowsBytes +
                           w::kInvFreqBytes)},
      {"= weights", static_cast<double>(w::kTotalBytes)},
      {"resid (fp32, T x (hidden + 32))",
       static_cast<double>(s::Resid(T) * 4)},
      {"wide (fp32, T x 2 kv width; trimmed layer K/V)",
       static_cast<double>(s::Wide(T) * 4)},
      {"xn (bf16, T x (hidden + 64))", static_cast<double>(s::Xn(T) * 2)},
      {"ctx (bf16, T x (q width + 64))", static_cast<double>(s::Ctx(T) * 2)},
      {"hbuf (bf16, T x (inter + 64))", static_cast<double>(s::Hbuf(T) * 2)},
      {"K and V fragments (f16, slots x 8 heads x 128, each)",
       static_cast<double>(2 * s::KvFrag(nkt) * 2)},
      {"Q fragments (f16, one 16-head pass)",
       static_cast<double>(s::QFrag(ntiles) * 2)},
      {"per-pair buffers (obuf, xq, hidden; P = 40)",
       static_cast<double>(s::Obuf(P) * 4 + s::Xq(P) * 2 + s::Hidden(P) * 4)},
  };
  double scratch = 0;
  for (std::size_t i = 5; i < sizeof rows / sizeof rows[0]; ++i)
    scratch += rows[i].bytes;
  std::printf("\nDevice memory, %s, from shape.hpp (the engine's allocation "
              "formulas), default budgets %d tokens / %d key slots, %zu pairs, "
              "%zu query tiles (bound):\n",
              shape::kModelName, shape::kDefaultBatchTokens,
              shape::kDefaultKvSlots, P, ntiles);
  for (const auto& r : rows)
    std::printf("  %-66s %14.0f B  %s\n", r.what, r.bytes, GiB(r.bytes).c_str());
  std::printf("  %-66s %14.0f B  %s\n", "= scratch at the default budgets",
              scratch, GiB(scratch).c_str());
  std::printf("  %-66s %14.0f B  %s\n", "= total", w::kTotalBytes + scratch,
              GiB(w::kTotalBytes + scratch).c_str());
  std::printf("  token-sized scratch per token: %zu B\n\n",
              s::kBytesPerToken);
}

// ---- 5. real checkpoint headers ---------------------------------------------
void RealHeaders(const std::string& dir) {
  ModelConfig cfg;
  std::string err;
  Expect(ReadModelConfig(dir, &cfg, &err), "real: config.json reads " + err);
  Expect(SupportedShape(cfg, &err), "real: the supported 8B shape");
  int yes = 0, no = 0;
  bool present = false;
  Expect(ReadLogitScoreIds(dir, &yes, &no, &present, &err) && present &&
             yes == shape::kYesId && no == shape::kNoId,
         "real: 1_LogitScore/config.json names 9693 / 2152");
  try {
    const WeightsIndex idx = WeightsIndex::Open(dir);
    std::size_t bf16 = 0;
    std::uint64_t bytes = 0;
    for (const auto& [name, t] : idx.tensors()) {
      bf16 += t.dtype == gufo::safetensors::Dtype::kBF16;
      bytes += t.end - t.begin;
    }
    std::printf("      %zu tensors in %zu files, %llu bytes of tensor data\n",
                idx.tensors().size(), idx.files().size(),
                static_cast<unsigned long long>(bytes));
    Expect(idx.sharded() && idx.files().size() == 5,
           "real: sharded, 5 shard files");
    Expect(idx.tensors().size() == 399 && bf16 == 399,
           "real: 399 tensors, all BF16");
    Expect(ExpectedTensors(cfg).size() == 399,
           "real: the engine reads 399 tensors at this shape");
    const std::string why = CheckTensors(idx, cfg);
    Expect(why.empty(), "real: every expected tensor resolves with its shape" +
                            (why.empty() ? "" : " (" + why + ")"));
    const TensorEntry* lm = idx.Find("lm_head.weight");
    Expect(lm != nullptr &&
               (static_cast<std::uint64_t>(std::max(yes, no)) + 1) *
                       static_cast<std::uint64_t>(cfg.hidden) * 2 <=
                   lm->end - lm->begin,
           "real: lm_head rows 9693 and 2152 lie inside lm_head.weight");
    Expect(bytes == 16377096192ULL,
           "real: tensor bytes equal the index's total_size 16,377,096,192");
  } catch (const std::exception& ex) {
    Expect(false, std::string("real: index and shard headers open: ") +
                      ex.what());
  }
}

}  // namespace

int main() {
  std::printf("-- 1. head split\n");
  CheckPermutation(32, 8, "8B 32/8");
  CheckPermutation(16, 8, "0.6B 16/8");
  Expect(hs::IsIdentity(hs::Order(16, 8)),
         "0.6B 16/8: the stored order is the identity");
  Expect(!hs::IsIdentity(hs::Order(32, 8)), "8B 32/8: the order is permuted");
  {
    // spell out the 8B halves
    bool a = true, b = true;
    for (int n = 0; n < 16; ++n) {
      a &= hs::SourceHead(n, 32, 8) % 4 < 2;
      b &= hs::SourceHead(16 + n, 32, 8) % 4 >= 2;
      a &= hs::SourceHead(n, 32, 8) ==
           4 * (n / 2) + (n % 2);  // j = 2 (h / 4) + (h % 4) % 2
    }
    Expect(a && b, "8B: pass A = heads with h % 4 < 2, pass B the others");
  }
  Expect(!hs::Supported(24, 8) && !hs::Supported(32, 4) &&
             !hs::Supported(12, 8) && !hs::Supported(8, 8) &&
             hs::Supported(64, 8),
         "refuses groupings that are not whole 16-over-8 passes");
  Expect(Throws([] { (void)hs::Order(24, 8); }), "Order(24, 8) throws");

  std::printf("-- 2. attention equivalence\n");
  const double d8 = AttentionEquivalence(32, 8, 128, 37, 48, 1234u, true);
  Expect(d8 <= 1e-5, "32 over 8: model order == two 16/8 passes with "
                     "permuted Q rows and O columns (1e-5)");
  const double d06 = AttentionEquivalence(16, 8, 128, 21, 32, 99u, false);
  Expect(d06 <= 1e-5, "16 over 8: one pass, identity (1e-5)");
  const double dsmall = AttentionEquivalence(32, 8, 8, 50, 16, 7u, false);
  Expect(dsmall <= 1e-5, "32 over 8 at head_dim 8 (1e-5)");

  std::printf("-- 3. weights index\n");
  const fs::path base = fs::temp_directory_path() /
                        ("qwen3_reranker_8b_plan_test_" +
                         std::to_string(std::random_device{}()));
  fs::create_directories(base);
  CheckWeightsIndex(base);
  std::error_code ec;
  fs::remove_all(base, ec);

  std::printf("-- 4. device memory\n");
  MemoryTable();

  std::printf("-- 5. real checkpoint headers\n");
  if (const char* env = std::getenv("QWEN3_RERANKER_8B_MODEL");
      env != nullptr && env[0] != '\0') {
    RealHeaders(env);
  } else {
    std::printf("SKIPPED  real checkpoint headers (set "
                "QWEN3_RERANKER_8B_MODEL to the model directory)\n");
  }
  std::printf("RESULT plan_test %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
