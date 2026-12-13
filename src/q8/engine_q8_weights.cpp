// SPDX-License-Identifier: MIT
#include "src/q8/engine_q8_weights.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <stdexcept>

#include "src/q8/q8_quantize.hpp"

namespace gufo::models::qwen3_reranker_8b::q8engine {
namespace {

using Clock = std::chrono::steady_clock;

double Seconds(Clock::time_point since) {
  return std::chrono::duration<double>(Clock::now() - since).count();
}

// Exact BF16 -> FP32 (the BF16 bits are the high half of the FP32 bits).
float WidenBf16(std::uint16_t bits) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

void WidenRow(const char* src, std::size_t count, float* dst) {
  for (std::size_t i = 0; i < count; ++i) {
    std::uint16_t b = 0;
    std::memcpy(&b, src + 2 * i, 2);
    dst[i] = WidenBf16(b);
  }
}

}  // namespace

const char* Name(DeviceType type) {
  switch (type) {
    case DeviceType::kQ8_0:
      return "Q8_0";
    case DeviceType::kBF16:
      return "BF16";
    case DeviceType::kF32:
      return "F32";
  }
  return "?";
}

std::vector<TensorSpec> LoadPlan(const ModelConfig& c) {
  using U = std::uint32_t;
  const U H = static_cast<U>(c.hidden), I = static_cast<U>(c.inter),
          D = static_cast<U>(c.head_dim),
          QW = static_cast<U>(c.heads) * static_cast<U>(c.head_dim),
          KW = static_cast<U>(c.kv_heads) * static_cast<U>(c.head_dim),
          V = static_cast<U>(c.vocab);
  std::vector<TensorSpec> plan;
  plan.reserve(2 + static_cast<std::size_t>(c.layers) * 11);
  plan.push_back({"model.embed_tokens.weight", Role::kEmbed, -1,
                  DeviceType::kBF16, V, H});
  plan.push_back({"model.norm.weight", Role::kFinalNorm, -1, DeviceType::kF32,
                  1, H});
  for (int l = 0; l < c.layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    plan.push_back({p + "input_layernorm.weight", Role::kInputNorm, l,
                    DeviceType::kF32, 1, H});
    plan.push_back(
        {p + "self_attn.q_proj.weight", Role::kQ, l, DeviceType::kQ8_0, QW, H});
    plan.push_back(
        {p + "self_attn.k_proj.weight", Role::kK, l, DeviceType::kQ8_0, KW, H});
    plan.push_back(
        {p + "self_attn.v_proj.weight", Role::kV, l, DeviceType::kQ8_0, KW, H});
    plan.push_back({p + "self_attn.q_norm.weight", Role::kQNorm, l,
                    DeviceType::kF32, 1, D});
    plan.push_back({p + "self_attn.k_norm.weight", Role::kKNorm, l,
                    DeviceType::kF32, 1, D});
    plan.push_back(
        {p + "self_attn.o_proj.weight", Role::kO, l, DeviceType::kQ8_0, H, QW});
    plan.push_back({p + "post_attention_layernorm.weight", Role::kPostNorm, l,
                    DeviceType::kF32, 1, H});
    plan.push_back(
        {p + "mlp.gate_proj.weight", Role::kGate, l, DeviceType::kQ8_0, I, H});
    plan.push_back(
        {p + "mlp.up_proj.weight", Role::kUp, l, DeviceType::kQ8_0, I, H});
    plan.push_back(
        {p + "mlp.down_proj.weight", Role::kDown, l, DeviceType::kQ8_0, H, I});
  }
  return plan;
}

std::size_t DeviceBytes(const TensorSpec& s) {
  const std::size_t rows = s.rows, cols = s.cols;
  switch (s.type) {
    case DeviceType::kQ8_0:
      return rows * GUFOEXT_Q8_NS::Q8RowBytes(cols);
    case DeviceType::kBF16:
      return rows * cols * 2;
    case DeviceType::kF32:
      return rows * cols * 4;
  }
  return 0;
}

std::size_t WeightBytes(const ModelConfig& cfg) {
  std::size_t total = 0;
  for (const TensorSpec& s : LoadPlan(cfg))
    total += DeviceBytes(s);
  return total;
}

std::string CheckCheckpoint(const WeightsIndex& index, const ModelConfig& cfg) {
  // The BF16 engine's refusals: every tensor of the checkpoint is BF16 (not
  // only the ones read), then every expected tensor present with its shape.
  for (const auto& [name, t] : index.tensors()) {
    if (t.dtype != safetensors::Dtype::kBF16)
      return "tensor " + name + " is " +
             std::string(safetensors::Name(t.dtype)) + ", not BF16";
  }
  if (std::string why = CheckTensors(index, cfg); !why.empty())
    return why;
  for (const TensorSpec& s : LoadPlan(cfg)) {
    if (s.type == DeviceType::kQ8_0 &&
        s.cols % GUFOEXT_Q8_NS::kQ8BlockValues != 0)
      return "tensor " + s.name + " has an input width of " +
             std::to_string(s.cols) +
             ", which Q8_0 blocks of 32 values cannot tile";
  }
  return {};
}

WeightLoader::WeightLoader(const std::string& dir, const ModelConfig& cfg,
                           unsigned threads)
    : cfg_(cfg), threads_(std::clamp(threads, 1U, 8U)) {
  index_ = std::make_unique<WeightsIndex>(WeightsIndex::Open(dir));
  if (std::string why = CheckCheckpoint(*index_, cfg_); !why.empty())
    throw std::runtime_error(why);
  reader_ = std::make_unique<TensorReader>(*index_);
  plan_ = LoadPlan(cfg_);
}

WeightLoader::~WeightLoader() = default;

void WeightLoader::Load(const TensorSpec& spec, HostTensor* out) {
  const std::vector<std::uint64_t> shape =
      spec.rows == 1 && spec.type == DeviceType::kF32
          ? std::vector<std::uint64_t>{spec.cols}
          : std::vector<std::uint64_t>{spec.rows, spec.cols};
  out->type = spec.type;
  out->rows = spec.rows;
  out->cols = spec.cols;
  const std::size_t count = static_cast<std::size_t>(spec.rows) * spec.cols;
  const auto read_start = Clock::now();
  if (spec.type == DeviceType::kBF16) {
    // As stored: read straight into the output, no second copy.
    reader_->ReadBf16(spec.name, shape, &out->bytes);
    read_seconds_ += Seconds(read_start);
    return;
  }
  reader_->ReadBf16(spec.name, shape, &staging_);
  read_seconds_ += Seconds(read_start);
  if (staging_.size() != count * 2)
    throw std::runtime_error("tensor " + spec.name + " has " +
                             std::to_string(staging_.size()) +
                             " bytes, expected " + std::to_string(count * 2));
  if (spec.type == DeviceType::kF32) {
    out->bytes.resize(count * 4);
    std::vector<float> wide(count);
    WidenRow(staging_.data(), count, wide.data());
    std::memcpy(out->bytes.data(), wide.data(), count * 4);
    return;
  }
  const auto quantize_start = Clock::now();
  out->bytes.resize(DeviceBytes(spec));
  GUFOEXT_Q8_NS::QuantizeQ8MatrixFromBf16(
      reinterpret_cast<const std::uint16_t*>(staging_.data()), spec.rows,
      spec.cols, reinterpret_cast<std::uint8_t*>(out->bytes.data()), threads_);
  quantize_seconds_ += Seconds(quantize_start);
}

void WeightLoader::HeadRows(int yes, int no, std::vector<float>* yes_row,
                            std::vector<float>* no_row) {
  const std::uint64_t H = static_cast<std::uint64_t>(cfg_.hidden);
  if (yes < 0 || no < 0 || yes >= cfg_.vocab || no >= cfg_.vocab)
    throw std::runtime_error("yes/no token ids " + std::to_string(yes) + " / " +
                             std::to_string(no) + " are outside the vocabulary");
  const std::string name =
      cfg_.tied ? "model.embed_tokens.weight" : "lm_head.weight";
  std::vector<char> row(static_cast<std::size_t>(H) * 2);
  const auto start = Clock::now();
  for (auto [id, dst] : {std::pair{yes, yes_row}, std::pair{no, no_row}}) {
    reader_->ReadRange(name, static_cast<std::uint64_t>(id) * H * 2, H * 2,
                       row.data());
    dst->resize(static_cast<std::size_t>(H));
    WidenRow(row.data(), static_cast<std::size_t>(H), dst->data());
  }
  read_seconds_ += Seconds(start);
}

std::vector<std::size_t> PackBatches(const std::vector<std::size_t>& lengths,
                                     std::size_t budget) {
  std::vector<std::size_t> ends;
  std::size_t i = 0;
  while (i < lengths.size()) {
    std::size_t tokens = lengths[i++];
    while (i < lengths.size() && tokens + lengths[i] <= budget)
      tokens += lengths[i++];
    ends.push_back(i);
  }
  return ends;
}

}  // namespace gufo::models::qwen3_reranker_8b::q8engine
