// head_split.hpp: query heads of a grouped-query model in the order the 16/8
// attention pass reads them (host only; used by the weight loader and the CPU
// plan test).
//
// The attention kernel (hip/rr_attn.hpp) and the fused qkv epilogue run 16
// query heads over 8 kv heads: local head j reads kv head j / 2. A model with
// G query heads per kv head (G = heads / kv_heads, even) is G / 2 independent
// such passes. Model head h (group g = h / G, rank r = h % G) runs in pass
// s = r / 2 as local head j = 2 g + r % 2, which reads kv head j / 2 = g = h / G.
//
//   Qwen3-Reranker-8B (32 over 8, G = 4): pass A = heads with h % 4 < 2, pass B
//   the others; j = 2 (h / 4) + (h % 4) % 2.
//   Qwen3-Reranker-0.6B (16 over 8, G = 2): one pass, j = h (the identity).
//
// Stored head n = 16 s + j. At load the rows of q_proj.weight and the columns
// of o_proj.weight are permuted into stored order (head_dim rows / columns per
// head); heads are independent, so attention over the stored order with the
// permuted O columns is the same arithmetic as the model's order.
#pragma once

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace gufo::models::qwen3_reranker_8b::head_split {

// Query and kv heads of one attention pass.
constexpr int kPassHeads = 16;
constexpr int kPassKvHeads = 8;

// True when the kernel's passes can run this grouping: 8 kv heads, an even
// number of query heads per kv head.
inline bool Supported(int heads, int kv_heads) {
  return kv_heads == kPassKvHeads && heads > 0 && heads % kv_heads == 0 &&
         (heads / kv_heads) % 2 == 0;
}

inline void Require(int heads, int kv_heads) {
  if (!Supported(heads, kv_heads))
    throw std::invalid_argument(
        "head split: " + std::to_string(heads) + " query heads over " +
        std::to_string(kv_heads) +
        " kv heads is not a whole number of 16-over-8 passes");
}

inline int Passes(int heads, int kv_heads) {
  Require(heads, kv_heads);
  return heads / kPassHeads;
}

// Stored head n -> the model head it holds.
inline int SourceHead(int n, int heads, int kv_heads) {
  Require(heads, kv_heads);
  const int group = heads / kv_heads;
  const int pass = n / kPassHeads, j = n % kPassHeads;
  return group * (j / 2) + 2 * pass + (j % 2);
}

// Model head h -> the stored head that holds it.
inline int StoredHead(int h, int heads, int kv_heads) {
  Require(heads, kv_heads);
  const int group = heads / kv_heads;
  const int g = h / group, r = h % group;
  return kPassHeads * (r / 2) + 2 * g + (r % 2);
}

// The kv head stored head n reads in its pass (the kernel's rule).
constexpr int PassKvHead(int n) {
  return (n % kPassHeads) / 2;
}

// order[n] = SourceHead(n): stored head n takes the model's head order[n].
inline std::vector<int> Order(int heads, int kv_heads) {
  std::vector<int> order(static_cast<std::size_t>(heads));
  for (int n = 0; n < heads; ++n)
    order[static_cast<std::size_t>(n)] = SourceHead(n, heads, kv_heads);
  return order;
}

inline bool IsIdentity(const std::vector<int>& order) {
  for (std::size_t n = 0; n < order.size(); ++n)
    if (order[n] != static_cast<int>(n))
      return false;
  return true;
}

// Rows in blocks: dst block n = src block order[n]; a block is block_bytes
// contiguous bytes (head_dim rows of a row-major matrix). dst and src must not
// overlap.
inline void PermuteRowBlocks(const char* src, char* dst,
                             const std::vector<int>& order,
                             std::size_t block_bytes) {
  for (std::size_t n = 0; n < order.size(); ++n)
    std::memcpy(dst + n * block_bytes,
                src + static_cast<std::size_t>(order[n]) * block_bytes,
                block_bytes);
}

// Columns in blocks of a row-major rows x (order.size() * block_cols) matrix
// of elem_bytes elements: dst column block n = src column block order[n].
inline void PermuteColumnBlocks(const char* src, char* dst, std::size_t rows,
                                const std::vector<int>& order,
                                std::size_t block_cols,
                                std::size_t elem_bytes) {
  const std::size_t block = block_cols * elem_bytes;
  const std::size_t row_bytes = order.size() * block;
  for (std::size_t r = 0; r < rows; ++r) {
    const char* s = src + r * row_bytes;
    char* d = dst + r * row_bytes;
    for (std::size_t n = 0; n < order.size(); ++n)
      std::memcpy(d + n * block,
                  s + static_cast<std::size_t>(order[n]) * block, block);
  }
}

// The stacked qkv weight the engine's GEMMs read, in rows:
//   [Q of pass 0 | K | V | Q of pass 1 | Q of pass 2 | ...]
// so pass 0 is one GEMM over [16 Q heads | 8 K heads | 8 V heads] exactly as
// in-tree, and pass s >= 1 a GEMM over its own 16 Q heads. pass_width = 16 *
// head_dim rows, kv_width = kv_heads * head_dim rows. (shape::QPassRow is
// this function at the compiled shape; the plan test checks they agree.)
constexpr int QPassRow(int pass, int pass_width, int kv_width) {
  return pass == 0 ? 0 : pass_width + 2 * kv_width + (pass - 1) * pass_width;
}
constexpr int KRow(int pass_width) {
  return pass_width;
}
constexpr int VRow(int pass_width, int kv_width) {
  return pass_width + kv_width;
}

// Builds the stacked qkv matrix (rows x cols, elem_bytes each, dense rows)
// from q_proj (heads * head_dim rows, model head order), k_proj and v_proj
// (kv_heads * head_dim rows each): Q rows permuted into stored head order and
// placed per pass at QPassRow, K at KRow, V at VRow. dst holds (heads + 2 *
// kv_heads) * head_dim rows.
inline void StackQkv(const char* q, const char* k, const char* v, char* dst,
                     int heads, int kv_heads, int head_dim, std::size_t cols,
                     std::size_t elem_bytes) {
  const std::vector<int> order = Order(heads, kv_heads);
  const std::size_t row = cols * elem_bytes;
  const std::size_t head_bytes = static_cast<std::size_t>(head_dim) * row;
  const int pass_width = kPassHeads * head_dim, kv_width = kv_heads * head_dim;
  for (int n = 0; n < heads; ++n) {
    const int pass = n / kPassHeads, j = n % kPassHeads;
    const std::size_t r0 =
        static_cast<std::size_t>(QPassRow(pass, pass_width, kv_width)) +
        static_cast<std::size_t>(j) * head_dim;
    std::memcpy(dst + r0 * row,
                q + static_cast<std::size_t>(order[static_cast<std::size_t>(n)]) *
                        head_bytes,
                head_bytes);
  }
  const std::size_t kv_bytes = static_cast<std::size_t>(kv_width) * row;
  std::memcpy(dst + static_cast<std::size_t>(KRow(pass_width)) * row, k,
              kv_bytes);
  std::memcpy(dst + static_cast<std::size_t>(VRow(pass_width, kv_width)) * row,
              v, kv_bytes);
}

}  // namespace gufo::models::qwen3_reranker_8b::head_split
