#include "src/engine.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <gufo/ext/safetensors.hpp>
#include <stdexcept>

#include "src/head_split.hpp"
#include "src/hip/kernels.hpp"
#include "src/hip/shape.hpp"
#include "src/weights_index.hpp"

namespace gufo::models::qwen3_reranker_8b {
namespace {

// Every shape number comes from src/hip/shape.hpp (8B by default; 0.6B in the
// QRR8B_SHAPE_06B regression build).
constexpr int kHidden = shape::kHidden;
constexpr int kInter = shape::kInter;
constexpr int kQWidth = shape::kQWidth;
constexpr int kKvWidth = shape::kKvWidth;
constexpr int kPasses = shape::kPasses;
constexpr int kPassWidth = shape::kPassWidth;
// Row pitches (elements) of the bf16 GEMM operands: k + 64, which keeps
// consecutive rows off a 2 KB stride
// (docs/internal/models/qwen3-reranker-0.6b/FORWARD.md, "Layer order"). Weights
// are repacked with the pitch at load; activations are produced with it.
constexpr int kLdH = shape::kLdH;  // k = hidden (qkv, gate/up inputs)
constexpr int kLdQ = shape::kLdQ;  // k = heads * head_dim (O input, context)
constexpr int kLdI = shape::kLdI;  // k = intermediate (down input)

// Rows of one attention pass's qkv GEMM (head_split.hpp, shape.hpp): pass 0 is
// [Q 16 heads | K | V] as in-tree, a later pass its own 16 Q heads.
constexpr int PassRows(int pass) {
  return pass == 0 ? shape::kPass0Rows : shape::kPassWidth;
}

// The config must be the shape this engine was compiled for.
bool ShapeMatchesBuild(const ModelConfig& c, std::string* why) {
  std::string bad;
  auto check = [&](const char* what, long long got, long long want) {
    if (got != want)
      bad += std::string(bad.empty() ? "" : ", ") + what + " " +
             std::to_string(got) + " (want " + std::to_string(want) + ")";
  };
  check("layers", c.layers, shape::kLayers);
  check("hidden", c.hidden, shape::kHidden);
  check("heads", c.heads, shape::kHeads);
  check("kv_heads", c.kv_heads, shape::kKvHeads);
  check("head_dim", c.head_dim, shape::kHeadDim);
  check("intermediate", c.inter, shape::kInter);
  check("vocab", c.vocab, shape::kVocab);
  check("tied embeddings", c.tied ? 1 : 0, shape::kTiedHead ? 1 : 0);
  if (!bad.empty() && why)
    *why = std::string("unsupported model shape for this engine build (") +
           shape::kModelName + "): " + bad;
  return bad.empty();
}

// HIP errors that leave the device or its context unusable (sticky faults,
// device gone). The runner reports them as kDeviceLost so the host marks the
// service lost; every other HIP error is an ordinary kFailed.
bool IsDeviceLoss(hipError_t e) {
  switch (e) {
    case hipErrorNoDevice:
    case hipErrorDeinitialized:
    case hipErrorECCNotCorrectable:
    case hipErrorIllegalAddress:
    case hipErrorLaunchFailure:
    case hipErrorLaunchTimeOut:
    case hipErrorAssert:
    case hipErrorContextIsDestroyed:
      return true;
    default:
      return false;
  }
}

struct DeviceError : std::runtime_error {
  DeviceError(const std::string& what, bool lost_device)
      : std::runtime_error(what), lost(lost_device) {}
  bool lost;
};

#define QRR_HIP(expr)                                                      \
  do {                                                                     \
    const hipError_t e_ = (expr);                                          \
    if (e_ != hipSuccess) {                                                \
      throw DeviceError(std::string(#expr) + ": " + hipGetErrorString(e_), \
                        IsDeviceLoss(e_));                                 \
    }                                                                      \
  } while (0)

template<typename T>
struct DevBuf {
  T* p{nullptr};
  std::size_t n{0};
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : p(o.p), n(o.n) {
    o.p = nullptr;
    o.n = 0;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      Free();
      p = o.p;
      n = o.n;
      o.p = nullptr;
      o.n = 0;
    }
    return *this;
  }
  ~DevBuf() { Free(); }
  void Free() {
    if (p != nullptr)
      (void)hipFree(p);
    p = nullptr;
    n = 0;
  }
  void Alloc(std::size_t count) {
    if (count <= n)
      return;
    Free();
    QRR_HIP(hipMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)));
    n = count;
  }
};

}  // namespace

struct Engine::Impl {
  ModelConfig cfg;
  EngineOptions opts;
  hipStream_t stream{nullptr};

  struct LayerW {
    DevBuf<std::uint16_t> in_norm, post_norm, q_norm, k_norm, wqkv, wo, wgu,
        wdown;
  };
  std::vector<LayerW> layers;
  DevBuf<std::uint16_t> embed, final_norm;
  // Untied head (8B): rows kYes and kNo of lm_head.weight, [yes | no]; the
  // rest of lm_head.weight is never uploaded. Tied (0.6B build): unused, the
  // rows are read from embed.
  DevBuf<std::uint16_t> head_rows;
  const std::uint16_t* head_yes{nullptr};
  const std::uint16_t* head_no{nullptr};
  DevBuf<float> inv_freq;
  std::int32_t kYes{shape::kYesId}, kNo{shape::kNoId};

  // activations
  DevBuf<std::int32_t> d_ncnt, d_ids, d_pos, d_last, d_tilepos;
  DevBuf<float> resid, wide, obuf;
  // Attention plan tables: the full plan (every layer but a trimmed last one)
  // and the trimmed last layer's plan.
  DevBuf<std::uint32_t> d_tiles, d_tiles2;
  DevBuf<std::int32_t> d_qrs, d_qrs2, d_zeros, d_rso, d_rs, d_rso2, d_rs2;
  DevBuf<std::uint16_t> kf, vf,
      qf;  // key/value/query fragment-layout buffers (one layer)
  DevBuf<std::uint16_t> xn, xq, ctx, hbuf;
  DevBuf<float> d_lyes, d_lno, d_margin, d_hidden;

  std::map<std::string, double> profile;
  std::vector<float> hidden_rows;
  std::vector<std::pair<const char*, hipEvent_t>> marks;
  std::vector<hipEvent_t> event_pool;
  std::size_t device_bytes{0};
  std::size_t weight_bytes{0};

  hipEvent_t NewEvent() {
    hipEvent_t e;
    QRR_HIP(hipEventCreate(&e));
    event_pool.push_back(e);
    return e;
  }
  void Mark(const char* name) {
    if (!opts.profile)
      return;
    hipEvent_t e = NewEvent();
    QRR_HIP(hipEventRecord(e, stream));
    marks.emplace_back(name, e);
  }
  void FlushMarks() {
    if (!opts.profile || marks.empty()) {
      return;
    }
    QRR_HIP(hipEventSynchronize(marks.back().second));
    for (std::size_t i = 1; i < marks.size(); ++i) {
      float ms = 0;
      QRR_HIP(hipEventElapsedTime(&ms, marks[i - 1].second, marks[i].second));
      profile[marks[i].first] += ms;
    }
    marks.clear();
    for (auto e : event_pool)
      (void)hipEventDestroy(e);
    event_pool.clear();
  }

  ~Impl() {
    for (auto e : event_pool)
      (void)hipEventDestroy(e);
    if (stream)
      (void)hipStreamDestroy(stream);
  }

  std::size_t BoundaryOf(const std::vector<std::int32_t>& ids) const {
    const auto& mk = opts.boundary_marker;
    if (mk.empty() || ids.size() < mk.size())
      return 0;
    for (std::size_t i = 0; i + mk.size() <= ids.size(); ++i) {
      if (std::equal(mk.begin(), mk.end(),
                     ids.begin() + static_cast<std::ptrdiff_t>(i)))
        return i + mk.size();
    }
    return 0;
  }
  void LoadWeights(const std::string& dir);
  void Upload(DevBuf<std::uint16_t>& dst, std::size_t offset_elems,
              const char* src, std::size_t elems);
  // rows x cols matrix into dst at row `row0`, row pitch ld (elements).
  void UploadRows(DevBuf<std::uint16_t>& dst, std::size_t row0, std::size_t ld,
                  const char* src, std::size_t rows, std::size_t cols);
  void Capacity(int tokens, int pairs, const k::AttnPlan& full,
                const k::AttnPlan& trim);
  Status Forward(const std::vector<const std::vector<std::int32_t>*>& batch,
                 const std::function<bool()>& cancelled, PairScore* out,
                 float* hidden, std::string* err, int shared);
};

void Engine::Impl::Upload(DevBuf<std::uint16_t>& dst, std::size_t offset_elems,
                          const char* src, std::size_t elems) {
  QRR_HIP(
      hipMemcpy(dst.p + offset_elems, src, elems * 2, hipMemcpyHostToDevice));
}

void Engine::Impl::UploadRows(DevBuf<std::uint16_t>& dst, std::size_t row0,
                              std::size_t ld, const char* src, std::size_t rows,
                              std::size_t cols) {
  QRR_HIP(hipMemcpy2D(dst.p + row0 * ld, ld * 2, src, cols * 2, cols * 2, rows,
                      hipMemcpyHostToDevice));
  QRR_HIP(hipDeviceSynchronize());  // the 2-D copy of pageable memory may
                                    // return before the host buffer is consumed
}

void Engine::Impl::LoadWeights(const std::string& dir) {
  // model.safetensors.index.json and its shards (one header parse each), or
  // the single model.safetensors of the in-tree layout.
  const WeightsIndex index = WeightsIndex::Open(dir);
  // The in-tree refusals: every tensor of the checkpoint is BF16, and each
  // tensor read has its expected shape (all checked before any upload).
  for (const auto& [name, t] : index.tensors()) {
    if (t.dtype != safetensors::Dtype::kBF16)
      throw std::runtime_error("tensor " + name + " is not BF16");
  }
  if (const std::string why = CheckTensors(index, cfg); !why.empty())
    throw std::runtime_error(why);
  TensorReader reader(index);
  std::vector<char> staging;
  std::vector<char> permuted;
  auto read = [&](const std::string& name,
                  const std::vector<std::uint64_t>& shape) -> const char* {
    reader.ReadBf16(name, shape, &staging);
    return staging.data();
  };
  auto put = [&](DevBuf<std::uint16_t>& dst, const std::string& name,
                 const std::vector<std::uint64_t>& shape) {
    const char* p = read(name, shape);
    const std::size_t e = staging.size() / 2;
    dst.Alloc(e);
    device_bytes += e * 2;
    Upload(dst, 0, p, e);
  };
  const std::uint64_t H = cfg.hidden, I = cfg.inter,
                      QW = static_cast<std::uint64_t>(cfg.heads) * cfg.head_dim,
                      KW = static_cast<std::uint64_t>(cfg.kv_heads) *
                           cfg.head_dim;
  put(embed, "model.embed_tokens.weight",
      {static_cast<std::uint64_t>(cfg.vocab), H});
  put(final_norm, "model.norm.weight", {H});
  if (cfg.tied) {
    head_yes = embed.p + static_cast<std::size_t>(kYes) * H;
    head_no = embed.p + static_cast<std::size_t>(kNo) * H;
  } else {
    // Two rows of lm_head.weight (H bf16 each), read straight from the file.
    head_rows.Alloc(2 * H);
    device_bytes += 2 * H * 2;
    std::vector<char> rows(static_cast<std::size_t>(H) * 2 * 2);
    reader.ReadRange("lm_head.weight", static_cast<std::uint64_t>(kYes) * H * 2,
                     H * 2, rows.data());
    reader.ReadRange("lm_head.weight", static_cast<std::uint64_t>(kNo) * H * 2,
                     H * 2, rows.data() + H * 2);
    Upload(head_rows, 0, rows.data(), 2 * H);
    head_yes = head_rows.p;
    head_no = head_rows.p + H;
  }
  // Query heads in attention-pass order (head_split.hpp): q_proj rows and
  // o_proj columns permuted per head. The identity at the 0.6B shape.
  const std::vector<int> order = head_split::Order(cfg.heads, cfg.kv_heads);
  std::vector<char> qbuf, kbuf, vbuf, stacked;
  layers.resize(static_cast<std::size_t>(cfg.layers));
  for (int l = 0; l < cfg.layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    LayerW& w = layers[static_cast<std::size_t>(l)];
    put(w.in_norm, p + "input_layernorm.weight", {H});
    put(w.post_norm, p + "post_attention_layernorm.weight", {H});
    put(w.q_norm, p + "self_attn.q_norm.weight",
        {static_cast<std::uint64_t>(cfg.head_dim)});
    put(w.k_norm, p + "self_attn.k_norm.weight",
        {static_cast<std::uint64_t>(cfg.head_dim)});
    // Linear weights are repacked with row pitch k + 64 (same bytes per row,
    // padding never read).
    auto alloc_pitched = [&](DevBuf<std::uint16_t>& dst, std::uint64_t rows,
                             std::size_t ld) {
      dst.Alloc(rows * ld);
      QRR_HIP(hipMemset(dst.p, 0, rows * ld * 2));
      device_bytes += rows * ld * 2;
    };
    // O: input columns in stored head order (the context's column order).
    {
      const char* src = read(p + "self_attn.o_proj.weight", {H, QW});
      permuted.resize(staging.size());
      head_split::PermuteColumnBlocks(src, permuted.data(), H, order,
                                      static_cast<std::size_t>(cfg.head_dim),
                                      2);
      alloc_pitched(w.wo, H, kLdQ);
      UploadRows(w.wo, 0, kLdQ, permuted.data(), H, QW);
    }
    {
      const char* src = read(p + "mlp.down_proj.weight", {H, I});
      alloc_pitched(w.wdown, H, kLdI);
      UploadRows(w.wdown, 0, kLdI, src, H, I);
    }
    // Fused projections: exact byte copies of the matrices, stacked row-wise
    // (row pitch k + 64). qkv rows: [Q of pass 0 | K | V | Q of pass 1 ...]
    // with the Q rows in stored head order (head_split::StackQkv; the GEMMs
    // read them at shape::QPassRow). At the 0.6B shape: [Q | K | V], in-tree.
    alloc_pitched(w.wqkv, QW + 2 * KW, kLdH);
    alloc_pitched(w.wgu, 2 * I, kLdH);
    reader.ReadBf16(p + "self_attn.q_proj.weight", {QW, H}, &qbuf);
    reader.ReadBf16(p + "self_attn.k_proj.weight", {KW, H}, &kbuf);
    reader.ReadBf16(p + "self_attn.v_proj.weight", {KW, H}, &vbuf);
    stacked.resize(static_cast<std::size_t>(QW + 2 * KW) * H * 2);
    head_split::StackQkv(qbuf.data(), kbuf.data(), vbuf.data(), stacked.data(),
                         cfg.heads, cfg.kv_heads, cfg.head_dim, H, 2);
    UploadRows(w.wqkv, 0, kLdH, stacked.data(), QW + 2 * KW, H);
    const char* g = read(p + "mlp.gate_proj.weight", {I, H});
    UploadRows(w.wgu, 0, kLdH, g, I, H);
    const char* u = read(p + "mlp.up_proj.weight", {I, H});
    UploadRows(w.wgu, I, kLdH, u, I, H);
  }
  std::vector<float> inv(static_cast<std::size_t>(cfg.head_dim / 2));
  for (int i = 0; i < cfg.head_dim / 2; ++i) {
    inv[static_cast<std::size_t>(i)] = static_cast<float>(std::pow(
        cfg.rope_theta, -(2.0 * i) / static_cast<double>(cfg.head_dim)));
  }
  inv_freq.Alloc(inv.size());
  QRR_HIP(
      hipMemcpy(inv_freq.p, inv.data(), inv.size() * 4, hipMemcpyHostToDevice));
  device_bytes += inv.size() * 4;
  weight_bytes = device_bytes;
}

void Engine::Impl::Capacity(int T, int P, const k::AttnPlan& full,
                            const k::AttnPlan& trim) {
  const std::size_t t = static_cast<std::size_t>(T),
                    p = static_cast<std::size_t>(P);
  auto grow = [&](auto& buf, std::size_t n) {
    const std::size_t before = buf.n;
    buf.Alloc(n);
    device_bytes += (buf.n - before) * sizeof(*buf.p);
  };
  const std::size_t nkt = std::max(full.nkt, trim.nkt),
                    ntiles = std::max(full.ntiles, trim.ntiles);
  grow(d_ncnt, t / 256 + 2);
  grow(d_ids, t);
  grow(d_pos, t);
  grow(d_last, p);
  grow(d_tilepos, p);
  // Sizes: shape::scratch (the formulas of the device-memory table).
  grow(resid, shape::scratch::Resid(t));
  grow(wide, shape::scratch::Wide(t));  // trimmed layer: fp32 K, V of every row
  grow(obuf, shape::scratch::Obuf(p));  // trimmed layer: per-pair O / down
  grow(d_zeros, p + 1);
  grow(d_qrs2, trim.q_row_slot.size());
  grow(d_tiles, full.tiles.size());
  grow(d_tiles2, trim.tiles.size());
  grow(d_qrs, full.q_row_slot.size());
  grow(d_rso, full.row_slot_off.size());
  grow(d_rs, full.row_slots.size());
  grow(d_rso2, trim.row_slot_off.size());
  grow(d_rs2, trim.row_slots.size());
  grow(kf, shape::scratch::KvFrag(nkt));
  grow(vf, shape::scratch::KvFrag(nkt));
  grow(qf, shape::scratch::QFrag(ntiles));  // one pass; the passes reuse it
  grow(xn, shape::scratch::Xn(t));
  grow(xq, shape::scratch::Xq(p));
  grow(ctx, shape::scratch::Ctx(t));
  grow(hbuf, shape::scratch::Hbuf(t));
  grow(d_lyes, p);
  grow(d_lno, p);
  grow(d_margin, p);
  grow(d_hidden, shape::scratch::Hidden(p));
}

Status Engine::Impl::Forward(
    const std::vector<const std::vector<std::int32_t>*>& batch,
    const std::function<bool()>& cancelled, PairScore* out, float* hidden,
    std::string* err, int shared) {
  const int P = static_cast<int>(batch.size());
  // Packed layout: [shared prefix rows (once)] [pair 0 rest] [pair 1 rest] ...
  int T = shared;
  for (const auto* s : batch)
    T += static_cast<int>(s->size()) - shared;

  std::vector<std::int32_t> ids(static_cast<std::size_t>(T)),
      pos(static_cast<std::size_t>(T)), last(static_cast<std::size_t>(P));
  std::vector<int> pair_off(static_cast<std::size_t>(P)),
      pair_n(static_cast<std::size_t>(P));
  int off = 0;
  if (shared > 0) {
    const auto& s = *batch[0];
    for (int i = 0; i < shared; ++i) {
      ids[static_cast<std::size_t>(i)] = s[static_cast<std::size_t>(i)];
      pos[static_cast<std::size_t>(i)] = i;
    }
    off = shared;
  }
  for (int p = 0; p < P; ++p) {
    const auto& s = *batch[static_cast<std::size_t>(p)];
    const int n = static_cast<int>(s.size()) - shared;
    for (int i = 0; i < n; ++i) {
      const std::size_t row = static_cast<std::size_t>(off + i);
      ids[row] = s[static_cast<std::size_t>(shared + i)];
      pos[row] = shared + i;
    }
    pair_off[static_cast<std::size_t>(p)] = off;
    pair_n[static_cast<std::size_t>(p)] = n;
    last[static_cast<std::size_t>(p)] = off + n - 1;
    off += n;
  }
  // Attention plans (kernels.hpp). Full plan: every packed row is a query; a
  // shared prefix is its own sequence and its K/V rows also feed the head of
  // each pair slot range. Trim plan (last layer only): one query per pair (the
  // last token), keys = prefix rows + the pair own rows. Canonical tiling: a
  // pair with boundary B (prefix of B tokens) is two sequences, positions [0,
  // B) and [B, n), in the packed layout of the shared mode too (prefix rows
  // then are the pair's own rows instead of the shared ones), so the tile table
  // of a prefix row is the same with or without sharing.
  std::vector<int> bnd(static_cast<std::size_t>(P), 0);
  if (shared == 0) {
    for (int p = 0; p < P; ++p) {
      const std::size_t b = BoundaryOf(*batch[static_cast<std::size_t>(p)]);
      if (b > 0 &&
          static_cast<int>(b) <
              static_cast<int>(batch[static_cast<std::size_t>(p)]->size()))
        bnd[static_cast<std::size_t>(p)] = static_cast<int>(b);
    }
  }
  std::vector<k::SeqSpec> specs;
  if (shared > 0)
    specs.push_back({0, shared, 0, 0, 0, 0});
  for (int p = 0; p < P; ++p) {
    const std::size_t sp = static_cast<std::size_t>(p);
    const int b = bnd[sp];
    if (b > 0) {
      specs.push_back({pair_off[sp], b, 0, 0, pair_off[sp], 0});
      specs.push_back({pair_off[sp] + b, pair_n[sp] - b, b, b, pair_off[sp] + b,
                       pair_off[sp]});
    } else {
      specs.push_back(
          {pair_off[sp], pair_n[sp], shared, shared, pair_off[sp], 0});
    }
  }
  const k::AttnPlan full = k::BuildAttnPlan(specs, T);
  k::AttnPlan trim;
  std::vector<std::int32_t> tilepos(static_cast<std::size_t>(P));
  if (opts.last_layer_trim) {
    std::vector<k::SeqSpec> ts;
    for (int p = 0; p < P; ++p) {
      const std::size_t sp = static_cast<std::size_t>(p);
      if (bnd[sp] > 0)
        ts.push_back({p, 1, pair_n[sp] - 1, bnd[sp], pair_off[sp] + bnd[sp],
                      pair_off[sp]});
      else
        ts.push_back({p, 1, shared + pair_n[sp] - 1, shared, pair_off[sp], 0});
      tilepos[sp] = shared + pair_n[sp] - 1;
    }
    trim = k::BuildAttnPlan(ts, T);
  }
  Capacity(T, P, full, trim);
  auto up = [&](auto& dev, const auto& host) {
    if (!host.empty()) {
      QRR_HIP(hipMemcpyAsync(dev.p, host.data(), host.size() * sizeof(host[0]),
                             hipMemcpyHostToDevice, stream));
    }
  };
  up(d_tiles, full.tiles);
  up(d_qrs, full.q_row_slot);
  up(d_rso, full.row_slot_off);
  up(d_rs, full.row_slots);
  up(d_tiles2, trim.tiles);
  up(d_qrs2, trim.q_row_slot);
  QRR_HIP(hipMemsetAsync(d_zeros.p, 0, static_cast<std::size_t>(P + 1) * 4,
                         stream));
  QRR_HIP(hipMemsetAsync(d_ncnt.p, 0, static_cast<std::size_t>(T / 256 + 2) * 4,
                         stream));
  up(d_rso2, trim.row_slot_off);
  up(d_rs2, trim.row_slots);
  up(d_ids, ids);
  up(d_pos, pos);
  up(d_last, last);
  up(d_tilepos, tilepos);
  // Fragment buffers are zeroed once per batch: pad slots are never written and
  // V pad slots must be zero. Every pass writes the same Q slots, so the pad
  // slots stay zero across passes.
  const std::size_t kvn =
      static_cast<std::size_t>(full.nkt) * shape::kKvFragTileElems * 2;
  QRR_HIP(hipMemsetAsync(kf.p, 0, kvn, stream));
  QRR_HIP(hipMemsetAsync(vf.p, 0, kvn, stream));
  QRR_HIP(hipMemsetAsync(
      qf.p, 0, static_cast<std::size_t>(full.ntiles) * shape::kQFragTileElems * 2,
      stream));
  // Layers run (EngineOptions::layers bisects; 0 = all).
  const int nl = opts.layers > 0 ? std::min(opts.layers, cfg.layers)
                                 : cfg.layers;

  Mark("start");
  k::EmbedGather(resid.p, embed.p, d_ids.p, T, stream);
  Mark("embed");
  bool in_norm_done = false;  // the previous layer's down GEMM already wrote
                              // this layer's input norm
  const float* delta =
      nullptr;  // pending residual add: only the trimmed last layer (per pair)
  for (int l = 0; l < nl; ++l) {
    if (cancelled) {
      QRR_HIP(hipStreamSynchronize(stream));
      if (cancelled()) {
        FlushMarks();
        return Status::kCancelled;
      }
    }
    LayerW& w = layers[static_cast<std::size_t>(l)];
    const bool is_trim = opts.last_layer_trim && l == nl - 1;
    if (!in_norm_done)
      k::AddNorm(resid.p, nullptr, nullptr, w.in_norm.p, xn.p, kLdH, T, cfg.eps,
                 stream);
    in_norm_done = false;
    Mark("norm");
    if (!is_trim) {
      // One qkv GEMM + attention per pass of 16 query heads (head_split.hpp):
      // pass 0 also writes K and V, every pass reads the same K/V fragments
      // and writes its 16 heads' context columns. One pass at the 0.6B shape.
      for (int s = 0; s < kPasses; ++s) {
        k::GemmQkvPrep(
            w.wqkv.p + static_cast<std::size_t>(shape::QPassRow(s)) * kLdH,
            xn.p, T, PassRows(s), kLdH, kLdH, d_pos.p, w.q_norm.p, w.k_norm.p,
            inv_freq.p, cfg.eps, d_rso.p, d_rs.p, kf.p, vf.p, full.nkt, qf.p,
            d_qrs.p, stream);
        Mark("gemm_qkv");
        k::AttentionPacked(nullptr, qf.p, kf.p, vf.p,
                           ctx.p + static_cast<std::size_t>(s) * kPassWidth,
                           d_tiles.p, full.ntiles, full.nkt, kLdQ, stream);
        Mark("attention");
      }
      // resid += O projection, then the post-attention norm of the finished
      // rows into xn
      k::GemmResidNorm(w.wo.p, ctx.p, resid.p, T, kHidden, kQWidth, kLdQ, kLdQ,
                       k::kLdR, d_ncnt.p, w.post_norm.p, xn.p, kLdH, cfg.eps,
                       stream);
      Mark("gemm_o");
      k::GemmGateUpSilu(w.wgu.p, xn.p, hbuf.p, T, kInter, kHidden, kLdH, kLdH,
                        kLdI, stream);  // silu(gate) * up, bf16
      Mark("gemm_gate_up");
      if (l + 1 < nl) {  // resid += down projection, then the next layer's
                         // input norm into xn
        k::GemmResidNorm(w.wdown.p, hbuf.p, resid.p, T, kHidden, kInter, kLdI,
                         kLdI, k::kLdR, d_ncnt.p,
                         layers[static_cast<std::size_t>(l) + 1].in_norm.p,
                         xn.p, kLdH, cfg.eps, stream);
        in_norm_done = true;
      } else {
        k::GemmResid(w.wdown.p, hbuf.p, resid.p, T, kHidden, kInter, kLdI,
                     kLdI, k::kLdR, stream);  // resid += down projection
      }
      Mark("gemm_down");
    } else {
      // Last layer: K and V for every token, everything else for each pair last
      // row only. K and V rows follow pass 0's Q rows.
      k::Gemm(w.wqkv.p + static_cast<std::size_t>(kPassWidth) * kLdH, xn.p,
              wide.p, T, 2 * kKvWidth, kHidden, kLdH, kLdH, 2 * kKvWidth,
              stream);
      Mark("gemm_qkv");
      QRR_HIP(hipMemsetAsync(
          kf.p, 0,
          static_cast<std::size_t>(trim.nkt) * shape::kKvFragTileElems * 2,
          stream));
      QRR_HIP(hipMemsetAsync(
          vf.p, 0,
          static_cast<std::size_t>(trim.nkt) * shape::kKvFragTileElems * 2,
          stream));
      QRR_HIP(hipMemsetAsync(
          qf.p, 0,
          static_cast<std::size_t>(trim.ntiles) * shape::kQFragTileElems * 2,
          stream));
      k::KvPrepFrag(wide.p, 2 * kKvWidth, d_pos.p, w.k_norm.p, inv_freq.p,
                    d_rso2.p, d_rs2.p, kf.p, vf.p, trim.nkt, T, cfg.eps,
                    stream);
      Mark("qkv_prep");
      k::GatherRowsBf16(xn.p, d_last.p, xq.p, kLdH, kLdH, P, stream);
      // Q of the P last rows through the same fused epilogue as the other
      // layers (rows own no K/V slots here), so the Q bits are those of an
      // untrimmed layer; one GEMM + attention per pass, as above.
      for (int s = 0; s < kPasses; ++s) {
        k::GemmQkvPrep(
            w.wqkv.p + static_cast<std::size_t>(shape::QPassRow(s)) * kLdH,
            xq.p, P, PassRows(s), kLdH, kLdH, d_tilepos.p, w.q_norm.p,
            w.k_norm.p, inv_freq.p, cfg.eps, d_zeros.p, d_rs2.p, kf.p, vf.p,
            trim.nkt, qf.p, d_qrs2.p, stream);
        Mark("gemm_qkv");
        k::AttentionPacked(nullptr, qf.p, kf.p, vf.p,
                           ctx.p + static_cast<std::size_t>(s) * kPassWidth,
                           d_tiles2.p, trim.ntiles, trim.nkt, kLdQ, stream);
        Mark("attention");
      }
      k::Gemm(w.wo.p, ctx.p, obuf.p, P, kHidden, kQWidth, kLdQ, kLdQ, kHidden,
              stream);
      Mark("gemm_o");
      k::AddNorm(resid.p, d_last.p, obuf.p, w.post_norm.p, xn.p, kLdH, P,
                 cfg.eps, stream);
      Mark("norm");
      k::GemmGateUpSilu(w.wgu.p, xn.p, hbuf.p, P, kInter, kHidden, kLdH, kLdH,
                        kLdI, stream);
      Mark("gemm_gate_up");
      k::Gemm(w.wdown.p, hbuf.p, obuf.p, P, kHidden, kInter, kLdI, kLdI,
              kHidden, stream);
      Mark("gemm_down");
      delta = obuf.p;  // indexed by pair
    }
    QRR_HIP(hipGetLastError());  // a failed kernel launch of this layer (the
                                 // kernels are launched asynchronously);
                                 // read and cleared, so the next request on
                                 // this thread does not inherit it
  }
  // Only the trimmed last layer leaves a pending per-pair residual delta for
  // the head; every other layer has already added its projections to resid.
  k::Head(resid.p, d_last.p, delta, final_norm.p, head_yes, head_no, d_lyes.p,
          d_lno.p, d_margin.p, hidden != nullptr ? d_hidden.p : nullptr, P,
          cfg.eps, stream);
  Mark("head");
  std::vector<float> ly(static_cast<std::size_t>(P)),
      ln(static_cast<std::size_t>(P)), mg(static_cast<std::size_t>(P));
  QRR_HIP(hipMemcpyAsync(ly.data(), d_lyes.p, ly.size() * 4,
                         hipMemcpyDeviceToHost, stream));
  QRR_HIP(hipMemcpyAsync(ln.data(), d_lno.p, ln.size() * 4,
                         hipMemcpyDeviceToHost, stream));
  QRR_HIP(hipMemcpyAsync(mg.data(), d_margin.p, mg.size() * 4,
                         hipMemcpyDeviceToHost, stream));
  if (hidden != nullptr) {
    QRR_HIP(hipMemcpyAsync(hidden, d_hidden.p,
                           static_cast<std::size_t>(P) * kHidden * 4,
                           hipMemcpyDeviceToHost, stream));
  }
  QRR_HIP(hipStreamSynchronize(stream));
  QRR_HIP(hipGetLastError());  // after the micro-batch: any launch or execution
                               // error that surfaced during the run
  FlushMarks();
  (void)err;
  for (int p = 0; p < P; ++p) {
    out[p].l_yes = ly[static_cast<std::size_t>(p)];
    out[p].l_no = ln[static_cast<std::size_t>(p)];
    out[p].margin = mg[static_cast<std::size_t>(p)];
  }
  return Status::kOk;
}

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::Create(const std::string& model_dir,
                                       const EngineOptions& opts,
                                       std::string* err) {
  try {
    auto impl = std::make_unique<Impl>();
    impl->opts = opts;
    if (!ReadModelConfig(model_dir, &impl->cfg, err))
      return nullptr;
    std::string why;
    if (!ShapeMatchesBuild(impl->cfg, &why)) {
      if (err)
        *err = why;
      return nullptr;
    }
    head_split::Require(impl->cfg.heads, impl->cfg.kv_heads);
    // The yes/no ids: 1_LogitScore/config.json when present, which must name
    // the ids the head reads.
    int yes = shape::kYesId, no = shape::kNoId;
    bool present = false;
    if (!ReadLogitScoreIds(model_dir, &yes, &no, &present, err))
      return nullptr;
    if (yes != shape::kYesId || no != shape::kNoId) {
      if (err)
        *err = "1_LogitScore/config.json names token ids " +
               std::to_string(yes) + " / " + std::to_string(no) +
               "; this engine reads 9693 (yes) / 2152 (no)";
      return nullptr;
    }
    QRR_HIP(hipStreamCreate(&impl->stream));
    impl->LoadWeights(model_dir);
    QRR_HIP(hipStreamSynchronize(impl->stream));
    return std::unique_ptr<Engine>(new Engine(std::move(impl)));
  } catch (const std::exception& e) {
    if (err)
      *err = e.what();
    return nullptr;
  }
}

Status Engine::Score(const std::vector<std::vector<std::int32_t>>& seqs,
                     const std::function<bool()>& cancelled,
                     std::vector<PairScore>* out, std::string* err,
                     std::size_t shared_prefix) {
  Impl& m = *impl_;
  try {
    out->assign(seqs.size(), PairScore{});
    m.hidden_rows.clear();
    if (m.opts.dump_hidden)
      m.hidden_rows.resize(seqs.size() * kHidden);
    for (std::size_t i = 0; i < seqs.size(); ++i) {
      if (seqs[i].empty()) {
        if (err)
          *err = "empty sequence at index " + std::to_string(i);
        return Status::kInvalid;
      }
      for (const std::int32_t id : seqs[i]) {
        if (id < 0 || id >= m.cfg.vocab) {
          if (err)
            *err = "token id out of range in sequence " + std::to_string(i);
          return Status::kInvalid;
        }
      }
    }
    if (shared_prefix > 0) {
      for (std::size_t q = 0; q < seqs.size(); ++q) {
        if (seqs[q].size() <= shared_prefix ||
            !std::equal(
                seqs[0].begin(),
                seqs[0].begin() + static_cast<std::ptrdiff_t>(shared_prefix),
                seqs[q].begin())) {
          if (err)
            *err = "sequence " + std::to_string(q) +
                   " does not start with the declared shared prefix";
          return Status::kInvalid;
        }
        if (m.BoundaryOf(seqs[q]) != shared_prefix) {
          if (err)
            *err = "sequence " + std::to_string(q) +
                   ": the shared prefix is not this pair's canonical boundary";
          return Status::kInvalid;
        }
      }
    }
    // Key slots a sequence of the attention plan owns: 32-aligned, holding
    // its prefix keys and its own (BuildAttnPlan).
    const auto aligned = [](std::size_t n) { return (n + 31) / 32 * 32; };
    // A pair's slots: with a shared prefix, one sequence over the prefix and
    // its own rows; without, its canonical boundary splits it in two, and the
    // second half also holds the keys before the boundary.
    const auto pair_slots = [&](const std::vector<std::int32_t>& s) {
      if (shared_prefix > 0)
        return aligned(s.size());
      const std::size_t b = m.BoundaryOf(s);
      return b > 0 && b < s.size() ? aligned(b) + aligned(s.size())
                                   : aligned(s.size());
    };
    std::size_t i = 0;
    while (i < seqs.size()) {
      std::vector<const std::vector<std::int32_t>*> batch;
      std::size_t j = i;
      std::size_t tokens = shared_prefix;
      std::size_t slots = aligned(shared_prefix);
      while (j < seqs.size() &&
             (batch.empty() ||
              (tokens + seqs[j].size() - shared_prefix <=
                   static_cast<std::size_t>(m.opts.max_batch_tokens) &&
               slots + pair_slots(seqs[j]) <=
                   static_cast<std::size_t>(m.opts.max_kv_slots)))) {
        batch.push_back(&seqs[j]);
        tokens += seqs[j].size() - shared_prefix;
        slots += pair_slots(seqs[j]);
        ++j;
      }
      const Status st = m.Forward(
          batch, cancelled, out->data() + i,
          m.opts.dump_hidden ? m.hidden_rows.data() + i * kHidden : nullptr,
          err,
          static_cast<int>(shared_prefix));
      if (st != Status::kOk)
        return st;
      i = j;
    }
    return Status::kOk;
  } catch (const DeviceError& e) {
    if (err)
      *err = e.what();
    return e.lost ? Status::kDeviceLost : Status::kFailed;
  } catch (const std::exception& e) {
    if (err)
      *err = e.what();
    return Status::kFailed;
  }
}

std::size_t Engine::Boundary(const std::vector<std::int32_t>& ids) const {
  return impl_->BoundaryOf(ids);
}

const ModelConfig& Engine::config() const {
  return impl_->cfg;
}
const std::map<std::string, double>& Engine::Profile() const {
  return impl_->profile;
}
void Engine::ResetProfile() {
  impl_->profile.clear();
}
const std::vector<float>& Engine::HiddenRows() const {
  return impl_->hidden_rows;
}
std::size_t Engine::DeviceBytes() const {
  return impl_->device_bytes;
}
std::size_t Engine::WeightBytes() const {
  return impl_->weight_bytes;
}
void Engine::SetOptions(const EngineOptions& opts) {
  impl_->opts = opts;
}
const EngineOptions& Engine::options() const {
  return impl_->opts;
}

}  // namespace gufo::models::qwen3_reranker_8b
