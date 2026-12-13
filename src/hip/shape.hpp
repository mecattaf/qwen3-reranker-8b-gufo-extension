// shape.hpp: every shape number of the engine and its kernels, compile time.
//
// Default: Qwen3-Reranker-8B. With QRR8B_SHAPE_06B defined (one test-only
// target, qwen3_reranker_8b_engine06b_test): Qwen3-Reranker-0.6B, the shape of
// Gufo's in-tree engine this one is generalised from, so that build runs the
// in-tree arithmetic against Gufo's own goldens.
//
// Plain C++ (no HIP): host-only code and the CPU tests include it too.
#pragma once

#include <cstddef>

#ifdef QRR8B_SHAPE_06B
#define QRR8B_SHAPE_NS shape_06b
#else
#define QRR8B_SHAPE_NS shape_8b
#endif

namespace gufo::models::qwen3_reranker_8b {
// The shape-dependent names live in an inline namespace named after the shape:
// the 0.6B regression binary links code built for both shapes (its own engine
// and kernels at 0.6B, the host library at 8B), and two different definitions
// of one inline name must never meet in a link.
inline namespace QRR8B_SHAPE_NS {
namespace shape {

#ifdef QRR8B_SHAPE_06B
constexpr const char* kModelName = "Qwen3-Reranker-0.6B";
constexpr int kLayers = 28;
constexpr int kHidden = 1024;
constexpr int kHeads = 16;
constexpr int kInter = 3072;
// The yes/no rows are rows of the tied embedding matrix.
constexpr bool kTiedHead = true;
// Gufo's in-tree budgets.
constexpr int kDefaultBatchTokens = 49152;
constexpr int kDefaultKvSlots = 98304;
#else
constexpr const char* kModelName = "Qwen3-Reranker-8B";
constexpr int kLayers = 36;
constexpr int kHidden = 4096;
constexpr int kHeads = 32;
constexpr int kInter = 12288;
// lm_head.weight is a separate tensor; only its yes/no rows are uploaded.
constexpr bool kTiedHead = false;
// About 4x the per-token scratch of the 0.6B: a quarter of its budgets.
constexpr int kDefaultBatchTokens = 16384;
constexpr int kDefaultKvSlots = 32768;
#endif

constexpr int kKvHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kVocab = 151669;
// Token ids of "yes" and "no" (1_LogitScore/config.json).
constexpr int kYesId = 9693;
constexpr int kNoId = 2152;

constexpr int kQWidth = kHeads * kHeadDim;     // 4096 (0.6B: 2048)
constexpr int kKvWidth = kKvHeads * kHeadDim;  // 1024 in both shapes

// The attention kernel and the fused qkv epilogue run one "pass" of 16 query
// heads over the 8 kv heads (local query head j reads kv head j / 2). A model
// with more query heads per kv head runs several passes over the same K/V
// fragments (head_split.hpp): 8B two, 0.6B one.
constexpr int kPassHeads = 2 * kKvHeads;            // 16
constexpr int kPassWidth = kPassHeads * kHeadDim;   // 2048
constexpr int kPasses = kHeads / kPassHeads;        // 2 (0.6B: 1)
// Stacked qkv weight rows: [Q of pass 0 | K | V | Q of pass 1 | ...]. Pass 0
// is one GEMM of kPass0Rows rows exactly as in-tree ([Q 2048 | K | V]); every
// later pass is a GEMM over its own kPassWidth Q rows.
constexpr int kPass0Rows = kPassWidth + 2 * kKvWidth;  // 4096
constexpr int kQkvRows = kQWidth + 2 * kKvWidth;       // 6144 (0.6B: 4096)
constexpr int QPassRow(int pass) {
  return pass == 0 ? 0 : kPass0Rows + (pass - 1) * kPassWidth;
}

// Row pitches (elements) of the bf16 GEMM operands: k + 64, which keeps
// consecutive rows off a 2 KB stride (FORWARD.md, "Layer order"). Weights are
// repacked with the pitch at load; activations are produced with it.
constexpr int kLdH = kHidden + 64;  // k = hidden (qkv, gate/up inputs)
constexpr int kLdQ = kQWidth + 64;  // k = heads * head_dim (O input, context)
constexpr int kLdI = kInter + 64;   // k = intermediate (down input)
// Row pitch of the fp32 residual stream (floats): + 128 bytes, for the same
// reason.
constexpr int kLdR = kHidden + 32;

// Attention fragment buffers (rr_attn.hpp): elements per 16-key tile of K (or
// of V) over all kv heads, and per 16-query tile of Q for one pass.
constexpr std::size_t kKvFragTileElems =
    static_cast<std::size_t>(kKvHeads) * kHeadDim * 16;
constexpr std::size_t kQFragTileElems =
    static_cast<std::size_t>(kPassHeads) * kHeadDim * 16;

// The row norms, the head and the fused residual-norm epilogue give each of a
// 256-thread block's threads kHidden / 256 elements of a row.
constexpr int kNormPerThread = kHidden / 256;

// ---- Device memory, from the same formulas the engine allocates with ----
// Weights (bytes): what LoadWeights uploads (bf16, linear weights at their row
// pitch; lm_head only as its two rows when untied).
namespace weights {
constexpr std::size_t kBf16 = 2;
constexpr std::size_t kQkvElems = static_cast<std::size_t>(kQkvRows) * kLdH;
constexpr std::size_t kOElems = static_cast<std::size_t>(kHidden) * kLdQ;
constexpr std::size_t kGateUpElems = static_cast<std::size_t>(2) * kInter * kLdH;
constexpr std::size_t kDownElems = static_cast<std::size_t>(kHidden) * kLdI;
constexpr std::size_t kNormElems = 2 * static_cast<std::size_t>(kHidden) +
                                   2 * static_cast<std::size_t>(kHeadDim);
constexpr std::size_t kLayerBytes =
    (kQkvElems + kOElems + kGateUpElems + kDownElems + kNormElems) * kBf16;
// The pitch padding (64 elements per linear weight row) inside kLayerBytes.
constexpr std::size_t kLayerPadBytes =
    (static_cast<std::size_t>(kQkvRows) + kHidden + 2 * kInter + kHidden) * 64 *
    kBf16;
constexpr std::size_t kEmbedBytes =
    static_cast<std::size_t>(kVocab) * kHidden * kBf16;
constexpr std::size_t kFinalNormBytes = static_cast<std::size_t>(kHidden) * kBf16;
constexpr std::size_t kHeadRowsBytes =
    kTiedHead ? 0 : 2 * static_cast<std::size_t>(kHidden) * kBf16;
constexpr std::size_t kInvFreqBytes = static_cast<std::size_t>(kHeadDim) / 2 * 4;
constexpr std::size_t kTotalBytes = kLayers * kLayerBytes + kEmbedBytes +
                                    kFinalNormBytes + kHeadRowsBytes +
                                    kInvFreqBytes;
}  // namespace weights

// Scratch (elements) of a forward of t packed tokens, p pairs, nkt key tiles
// and ntiles query tiles: Engine::Impl::Capacity grows each buffer to these.
namespace scratch {
constexpr std::size_t Resid(std::size_t t) { return t * kLdR; }            // f32
constexpr std::size_t Wide(std::size_t t) { return t * 2 * kKvWidth; }     // f32
constexpr std::size_t Obuf(std::size_t p) { return p * kHidden; }          // f32
constexpr std::size_t KvFrag(std::size_t nkt) { return nkt * kKvFragTileElems; }  // f16, K and V each
constexpr std::size_t QFrag(std::size_t ntiles) { return ntiles * kQFragTileElems; }  // f16, one pass
constexpr std::size_t Xn(std::size_t t) { return t * kLdH; }               // bf16
constexpr std::size_t Xq(std::size_t p) { return p * kLdH; }               // bf16
constexpr std::size_t Ctx(std::size_t t) { return t * kLdQ; }              // bf16
constexpr std::size_t Hbuf(std::size_t t) { return t * kLdI; }             // bf16
constexpr std::size_t Hidden(std::size_t p) { return p * kHidden; }        // f32
// Bytes of the token-sized buffers (resid, wide, xn, ctx, hbuf) per token.
constexpr std::size_t kBytesPerToken = (Resid(1) + Wide(1)) * 4 +
                                       (Xn(1) + Ctx(1) + Hbuf(1)) * 2;
}  // namespace scratch

static_assert(kHeadDim == 128, "the kernels are written for head_dim 128");
static_assert(kKvHeads == 8, "the attention pass is 16 query over 8 kv heads");
static_assert(kHeads % kPassHeads == 0 && kPasses >= 1,
              "query heads must be a multiple of the 16-head pass");
static_assert(kHidden % 256 == 0, "row norms need hidden % 256 == 0");
static_assert(kHidden % 128 == 0 && kInter % 64 == 0 && kQWidth % 64 == 0,
              "GEMM shapes need n % 128 == 0 and k % 64 == 0");
static_assert(kPass0Rows == 4096,
              "pass 0 of the fused qkv epilogue is [16 Q | 8 K | 8 V] heads");

}  // namespace shape
}  // inline namespace QRR8B_SHAPE_NS
}  // namespace gufo::models::qwen3_reranker_8b
