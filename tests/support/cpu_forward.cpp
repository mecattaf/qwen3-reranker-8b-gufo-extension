#include "tests/support/cpu_forward.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "src/head_split.hpp"
#include "src/weights_index.hpp"

namespace gufo::models::qwen3_reranker_8b::cpuref {
namespace {

using Vec = std::vector<float>;

float Bf(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
Vec ToFloat(const std::vector<char>& bf16) {
  Vec out(bf16.size() / 2);
  const auto* p = reinterpret_cast<const std::uint16_t*>(bf16.data());
  for (std::size_t i = 0; i < out.size(); ++i)
    out[i] = Bf(p[i]);
  return out;
}

// A 2-row x 4-token tile of dot products over K (8 fp32 lanes per partial
// sum, then a fixed pairwise reduction). Written with GCC vector types so it
// is SIMD without -O3 or -march; an AVX2/FMA copy is used when the CPU has it
// (fma rounds once per product: a test oracle within --tol, not bit-matched).
#if defined(__GNUC__) && !defined(__clang__)
// Internal, always-inlined helpers: the vector ABI note does not apply.
#pragma GCC diagnostic ignored "-Wpsabi"
#endif
typedef float V8 __attribute__((vector_size(32)));

inline __attribute__((always_inline)) V8 Load8(const float* p) {
  V8 v;
  std::memcpy(&v, p, sizeof v);
  return v;
}
inline __attribute__((always_inline)) float Sum8(V8 v) {
  return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
}
// out[i * 2 + r] = x[i] . w[r]  (i < nt <= 4 tokens, r < nr <= 2 rows)
inline __attribute__((always_inline)) void TileBody(const float* x,
                                                    std::size_t ldx, int nt,
                                                    const float* w,
                                                    std::size_t ldw, int nr,
                                                    int K, float* out) {
  V8 acc[4][2] = {};
  const int k8 = K / 8 * 8;
  const float* w1 = nr > 1 ? w + ldw : w;
  for (int k = 0; k < k8; k += 8) {
    const V8 a = Load8(w + k), b = Load8(w1 + k);
    for (int i = 0; i < 4; ++i) {
      if (i >= nt)
        break;
      const V8 xv = Load8(x + static_cast<std::size_t>(i) * ldx + k);
      acc[i][0] += xv * a;
      acc[i][1] += xv * b;
    }
  }
  for (int i = 0; i < nt; ++i)
    for (int r = 0; r < nr; ++r) {
      float s = Sum8(acc[i][r]);
      for (int k = k8; k < K; ++k)
        s += x[static_cast<std::size_t>(i) * ldx + static_cast<std::size_t>(k)] *
             (r ? w1 : w)[k];
      out[i * 2 + r] = s;
    }
}
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("avx2,fma"))) void TileAvx2(const float* x,
                                                  std::size_t ldx, int nt,
                                                  const float* w,
                                                  std::size_t ldw, int nr,
                                                  int K, float* out) {
  TileBody(x, ldx, nt, w, ldw, nr, K, out);
}
const bool kAvx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
const bool kAvx2 = false;
#endif
void Tile(const float* x, std::size_t ldx, int nt, const float* w,
          std::size_t ldw, int nr, int K, float* out) {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  if (kAvx2) {
    TileAvx2(x, ldx, nt, w, ldw, nr, K, out);
    return;
  }
#endif
  TileBody(x, ldx, nt, w, ldw, nr, K, out);
}

// y[t][n] (row pitch ldy) = x[t][:K] . w[r0 + n][:K]
void MatMulT(const Vec& x, int T, int K, const Vec& w, int r0, int N, float* y,
             int ldy, int threads) {
  auto work = [&](int n0, int n1) {
    float out[8];
    for (int n = n0; n < n1; n += 2) {
      const int nr = std::min(2, n1 - n);
      const float* wr = w.data() + static_cast<std::size_t>(r0 + n) * K;
      for (int t = 0; t < T; t += 4) {
        const int nt = std::min(4, T - t);
        Tile(x.data() + static_cast<std::size_t>(t) * K,
             static_cast<std::size_t>(K), nt, wr, static_cast<std::size_t>(K),
             nr, K, out);
        for (int i = 0; i < nt; ++i)
          for (int r = 0; r < nr; ++r)
            y[static_cast<std::size_t>(t + i) * ldy + n + r] = out[i * 2 + r];
      }
    }
  };
  const int nt = std::max(1, std::min(threads, N / 64));
  std::vector<std::thread> pool;
  for (int i = 0; i < nt; ++i)
    pool.emplace_back(work, N * i / nt, N * (i + 1) / nt);
  for (auto& th : pool)
    th.join();
}

// out[t] = rmsnorm(x[t]) * w (hidden H), fp32 as transformers' Qwen3RMSNorm.
Vec RmsNorm(const Vec& x, int T, int H, const Vec& w, float eps) {
  Vec out(x.size());
  for (int t = 0; t < T; ++t) {
    const float* r = x.data() + static_cast<std::size_t>(t) * H;
    double ss = 0;
    for (int i = 0; i < H; ++i)
      ss += static_cast<double>(r[i]) * r[i];
    const float inv =
        static_cast<float>(1.0 / std::sqrt(ss / H + static_cast<double>(eps)));
    for (int i = 0; i < H; ++i)
      out[static_cast<std::size_t>(t) * H + i] = w[static_cast<std::size_t>(i)] *
                                                   (r[i] * inv);
  }
  return out;
}

// qk-norm + NeoX RoPE (rotate_half) of one head of D values in place.
void NormRope(float* x, const Vec& nw, const Vec& inv_freq, int pos, int D,
              float eps) {
  double ss = 0;
  for (int d = 0; d < D; ++d)
    ss += static_cast<double>(x[d]) * x[d];
  const float inv =
      static_cast<float>(1.0 / std::sqrt(ss / D + static_cast<double>(eps)));
  std::vector<float> y(static_cast<std::size_t>(D));
  for (int d = 0; d < D; ++d)
    y[static_cast<std::size_t>(d)] = nw[static_cast<std::size_t>(d)] * (x[d] * inv);
  for (int i = 0; i < D / 2; ++i) {
    const float a = static_cast<float>(pos) * inv_freq[static_cast<std::size_t>(i)];
    const double c = std::cos(static_cast<double>(a)),
                 s = std::sin(static_cast<double>(a));
    const double y0 = y[static_cast<std::size_t>(i)],
                 y1 = y[static_cast<std::size_t>(i + D / 2)];
    x[i] = static_cast<float>(y0 * c - y1 * s);
    x[i + D / 2] = static_cast<float>(y1 * c + y0 * s);
  }
}

// Causal attention of one query head over one kv head (row pitches ldq, ldkv,
// ldo; D values from the given pointers).
void Attend(const float* q, int ldq, const float* k, const float* v, int ldkv,
            float* out, int ldo, int T, int D) {
  const double scale = 1.0 / std::sqrt(static_cast<double>(D));
  std::vector<double> s(static_cast<std::size_t>(T));
  for (int i = 0; i < T; ++i) {
    double mx = -1e300;
    for (int j = 0; j <= i; ++j) {
      double a = 0;
      for (int d = 0; d < D; ++d)
        a += static_cast<double>(q[static_cast<std::size_t>(i) * ldq + d]) *
             k[static_cast<std::size_t>(j) * ldkv + d];
      s[static_cast<std::size_t>(j)] = a * scale;
      mx = std::max(mx, s[static_cast<std::size_t>(j)]);
    }
    double sum = 0;
    for (int j = 0; j <= i; ++j)
      sum += (s[static_cast<std::size_t>(j)] =
                  std::exp(s[static_cast<std::size_t>(j)] - mx));
    for (int d = 0; d < D; ++d) {
      double a = 0;
      for (int j = 0; j <= i; ++j)
        a += s[static_cast<std::size_t>(j)] *
             v[static_cast<std::size_t>(j) * ldkv + d];
      out[static_cast<std::size_t>(i) * ldo + d] = static_cast<float>(a / sum);
    }
  }
}

}  // namespace

std::vector<CpuPairResult> CpuForward(
    const std::string& model_dir, const ModelConfig& cfg,
    const std::vector<std::vector<std::int32_t>>& seqs,
    const CpuForwardOptions& o) {
  const WeightsIndex index = WeightsIndex::Open(model_dir);
  if (const std::string why = CheckTensors(index, cfg); !why.empty())
    throw std::runtime_error(why);
  TensorReader reader(index);
  const int H = cfg.hidden, D = cfg.head_dim, I = cfg.inter;
  const int QW = cfg.heads * D, KW = cfg.kv_heads * D;
  const int group = cfg.heads / cfg.kv_heads;
  const int L = o.layers > 0 ? std::min(o.layers, cfg.layers) : cfg.layers;
  const std::size_t S = seqs.size();
  std::vector<char> buf;
  auto vec = [&](const std::string& name, std::vector<std::uint64_t> shape) {
    reader.ReadBf16(name, shape, &buf);
    return ToFloat(buf);
  };
  using U = std::uint64_t;
  const U uH = static_cast<U>(H), uD = static_cast<U>(D),
          uQW = static_cast<U>(QW), uKW = static_cast<U>(KW),
          uI = static_cast<U>(I);

  Vec inv_freq(static_cast<std::size_t>(D / 2));
  for (int i = 0; i < D / 2; ++i)  // fp32, as transformers builds it
    inv_freq[static_cast<std::size_t>(i)] =
        1.0F / static_cast<float>(std::pow(cfg.rope_theta,
                                           static_cast<double>(2 * i) / D));

  // Residual streams: embedding rows, read row by row (never the whole table).
  std::vector<Vec> x(S);
  std::vector<char> row(static_cast<std::size_t>(H) * 2);
  for (std::size_t s = 0; s < S; ++s) {
    x[s].resize(seqs[s].size() * static_cast<std::size_t>(H));
    for (std::size_t t = 0; t < seqs[s].size(); ++t) {
      reader.ReadRange("model.embed_tokens.weight",
                       static_cast<U>(seqs[s][t]) * uH * 2, uH * 2, row.data());
      const Vec r = ToFloat(row);
      std::copy(r.begin(), r.end(), x[s].begin() + static_cast<std::ptrdiff_t>(t) * H);
    }
  }
  const int passes = head_split::Passes(cfg.heads, cfg.kv_heads);
  const int pass_w = head_split::kPassHeads * D;
  for (int l = 0; l < L; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    const Vec in_norm = vec(p + "input_layernorm.weight", {uH});
    const Vec post_norm = vec(p + "post_attention_layernorm.weight", {uH});
    const Vec q_norm = vec(p + "self_attn.q_norm.weight", {uD});
    const Vec k_norm = vec(p + "self_attn.k_norm.weight", {uD});
    std::vector<Vec> h(S), ctx(S);
    for (std::size_t s = 0; s < S; ++s) {
      h[s] = RmsNorm(x[s], static_cast<int>(seqs[s].size()), H, in_norm, cfg.eps);
      ctx[s].assign(seqs[s].size() * static_cast<std::size_t>(QW), 0.0F);
    }
    // ---- attention ----
    std::vector<char> qb, kb, vb;
    reader.ReadBf16(p + "self_attn.q_proj.weight", {uQW, uH}, &qb);
    reader.ReadBf16(p + "self_attn.k_proj.weight", {uKW, uH}, &kb);
    reader.ReadBf16(p + "self_attn.v_proj.weight", {uKW, uH}, &vb);
    if (o.engine_layout) {
      std::vector<char> stacked(qb.size() + kb.size() + vb.size());
      head_split::StackQkv(qb.data(), kb.data(), vb.data(), stacked.data(),
                           cfg.heads, cfg.kv_heads, D, uH, 2);
      const Vec w = ToFloat(stacked);
      for (std::size_t s = 0; s < S; ++s) {
        const int T = static_cast<int>(seqs[s].size());
        Vec kk(static_cast<std::size_t>(T) * KW), vv(kk.size());
        for (int ps = 0; ps < passes; ++ps) {
          // One GEMM per pass: pass 0 [16 Q heads | K | V], later 16 Q heads.
          const int r0 = head_split::QPassRow(ps, pass_w, KW);
          const int n = ps == 0 ? pass_w + 2 * KW : pass_w;
          Vec y(static_cast<std::size_t>(T) * n);
          MatMulT(h[s], T, H, w, r0, n, y.data(), n, o.threads);
          for (int t = 0; t < T; ++t) {
            float* yt = y.data() + static_cast<std::size_t>(t) * n;
            for (int j = 0; j < head_split::kPassHeads; ++j)
              NormRope(yt + static_cast<std::size_t>(j) * D, q_norm, inv_freq,
                       t, D, cfg.eps);
            if (ps == 0) {
              std::copy(yt + pass_w, yt + pass_w + KW,
                        kk.begin() + static_cast<std::ptrdiff_t>(t) * KW);
              std::copy(yt + pass_w + KW, yt + pass_w + 2 * KW,
                        vv.begin() + static_cast<std::ptrdiff_t>(t) * KW);
              for (int g = 0; g < cfg.kv_heads; ++g)
                NormRope(kk.data() + static_cast<std::size_t>(t) * KW +
                             static_cast<std::size_t>(g) * D,
                         k_norm, inv_freq, t, D, cfg.eps);
            }
          }
          // The kernel's pass: local head j reads kv head j / 2.
          for (int j = 0; j < head_split::kPassHeads; ++j)
            Attend(y.data() + static_cast<std::size_t>(j) * D, n,
                   kk.data() + static_cast<std::size_t>(j / 2) * D,
                   vv.data() + static_cast<std::size_t>(j / 2) * D, KW,
                   ctx[s].data() + static_cast<std::size_t>(ps) * pass_w +
                       static_cast<std::size_t>(j) * D,
                   QW, T, D);
        }
      }
    } else {
      const Vec wq = ToFloat(qb), wk = ToFloat(kb), wv = ToFloat(vb);
      for (std::size_t s = 0; s < S; ++s) {
        const int T = static_cast<int>(seqs[s].size());
        Vec q(static_cast<std::size_t>(T) * QW), kk(static_cast<std::size_t>(T) * KW),
            vv(kk.size());
        MatMulT(h[s], T, H, wq, 0, QW, q.data(), QW, o.threads);
        MatMulT(h[s], T, H, wk, 0, KW, kk.data(), KW, o.threads);
        MatMulT(h[s], T, H, wv, 0, KW, vv.data(), KW, o.threads);
        for (int t = 0; t < T; ++t) {
          for (int hh = 0; hh < cfg.heads; ++hh)
            NormRope(q.data() + static_cast<std::size_t>(t) * QW +
                         static_cast<std::size_t>(hh) * D,
                     q_norm, inv_freq, t, D, cfg.eps);
          for (int g = 0; g < cfg.kv_heads; ++g)
            NormRope(kk.data() + static_cast<std::size_t>(t) * KW +
                         static_cast<std::size_t>(g) * D,
                     k_norm, inv_freq, t, D, cfg.eps);
        }
        for (int hh = 0; hh < cfg.heads; ++hh)
          Attend(q.data() + static_cast<std::size_t>(hh) * D, QW,
                 kk.data() + static_cast<std::size_t>(hh / group) * D,
                 vv.data() + static_cast<std::size_t>(hh / group) * D, KW,
                 ctx[s].data() + static_cast<std::size_t>(hh) * D, QW, T, D);
      }
    }
    // ---- O projection (columns in the context's head order) ----
    {
      reader.ReadBf16(p + "self_attn.o_proj.weight", {uH, uQW}, &buf);
      Vec wo;
      if (o.engine_layout) {
        std::vector<char> perm(buf.size());
        head_split::PermuteColumnBlocks(buf.data(), perm.data(), uH,
                                        head_split::Order(cfg.heads, cfg.kv_heads),
                                        uD, 2);
        wo = ToFloat(perm);
      } else {
        wo = ToFloat(buf);
      }
      for (std::size_t s = 0; s < S; ++s) {
        const int T = static_cast<int>(seqs[s].size());
        Vec y(static_cast<std::size_t>(T) * H);
        MatMulT(ctx[s], T, QW, wo, 0, H, y.data(), H, o.threads);
        for (std::size_t i = 0; i < y.size(); ++i)
          x[s][i] += y[i];
      }
    }
    // ---- MLP ----
    std::vector<Vec> act(S);
    for (std::size_t s = 0; s < S; ++s) {
      const int T = static_cast<int>(seqs[s].size());
      h[s] = RmsNorm(x[s], T, H, post_norm, cfg.eps);
      act[s].assign(static_cast<std::size_t>(T) * I, 0.0F);
    }
    {
      const Vec wg = vec(p + "mlp.gate_proj.weight", {uI, uH});
      for (std::size_t s = 0; s < S; ++s)
        MatMulT(h[s], static_cast<int>(seqs[s].size()), H, wg, 0, I,
                act[s].data(), I, o.threads);
    }
    {
      const Vec wu = vec(p + "mlp.up_proj.weight", {uI, uH});
      for (std::size_t s = 0; s < S; ++s) {
        const int T = static_cast<int>(seqs[s].size());
        Vec u(static_cast<std::size_t>(T) * I);
        MatMulT(h[s], T, H, wu, 0, I, u.data(), I, o.threads);
        for (std::size_t i = 0; i < u.size(); ++i) {
          const float g = act[s][i];
          act[s][i] = (g / (1.0F + std::exp(-g))) * u[i];
        }
      }
    }
    {
      const Vec wd = vec(p + "mlp.down_proj.weight", {uH, uI});
      for (std::size_t s = 0; s < S; ++s) {
        const int T = static_cast<int>(seqs[s].size());
        Vec y(static_cast<std::size_t>(T) * H);
        MatMulT(act[s], T, I, wd, 0, H, y.data(), H, o.threads);
        for (std::size_t i = 0; i < y.size(); ++i)
          x[s][i] += y[i];
      }
    }
  }
  // ---- head: final norm of the last row, the two rows ----
  const Vec final_norm = vec("model.norm.weight", {uH});
  const std::string head = cfg.tied ? "model.embed_tokens.weight"
                                    : "lm_head.weight";
  reader.ReadRange(head, static_cast<U>(o.yes_id) * uH * 2, uH * 2, row.data());
  const Vec yes = ToFloat(row);
  reader.ReadRange(head, static_cast<U>(o.no_id) * uH * 2, uH * 2, row.data());
  const Vec no = ToFloat(row);
  std::vector<CpuPairResult> out(S);
  for (std::size_t s = 0; s < S; ++s) {
    const int T = static_cast<int>(seqs[s].size());
    Vec last(x[s].end() - H, x[s].end());
    const Vec hn = RmsNorm(last, 1, H, final_norm, cfg.eps);
    (void)T;
    double dy = 0, dn = 0;
    for (int i = 0; i < H; ++i) {
      dy += static_cast<double>(hn[static_cast<std::size_t>(i)]) *
            yes[static_cast<std::size_t>(i)];
      dn += static_cast<double>(hn[static_cast<std::size_t>(i)]) *
            no[static_cast<std::size_t>(i)];
    }
    out[s].l_yes = dy;
    out[s].l_no = dn;
    out[s].margin = dy - dn;
    out[s].hidden = hn;
  }
  return out;
}

}  // namespace gufo::models::qwen3_reranker_8b::cpuref
