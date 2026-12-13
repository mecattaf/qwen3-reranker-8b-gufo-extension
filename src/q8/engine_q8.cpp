// SPDX-License-Identifier: MIT
// The Qwen3-Reranker-8B forward pass on Q8_0 weights. Adapted from the
// Qwen3-Embedding-8B extension's encoder runtime (mecattaf/
// qwen3-embedding-8b-gufo-extension v0.2.0 0b2f6e0, src/hip/
// encoder_runtime.cpp, MIT), whose structure (DeviceBuffer, OnDevice,
// DeviceUsable, Create = upload + allocate + warm up) comes from Gufo's
// EmbeddingGemma 2 encoder runtime (v0.33.0, src/models/embedding_gemma2/hip/
// encoder_runtime.cpp, MIT, gufo contributors); the kernels are src/q8/ops.hip.
// Changed from the donor: the weights come from the safetensors checkpoint
// through q8engine::WeightLoader (quantized at load, one tensor at a time)
// instead of a mapped GGUF; the llama.cpp q8_1 activation rounding and its
// per-row styles are gone (exact activations only); the output is the
// final-normed last row of each sequence, not L2-normalized, read by the yes/no
// head on the host; cancellation is polled between layers.
#include "src/q8/engine_q8.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/hip/shape.hpp"
#include "src/q8/engine_q8_weights.hpp"
#include "src/q8/ops.hpp"

// Throws std::runtime_error naming the call, file and line when a HIP call
// fails. Local copy of Gufo's HIP_CHECK (v0.41.0 06aea4c2,
// src/runtime/hip/hip_utils.hpp, MIT, gufo contributors), as in the donor.
#define QRR8B_Q8_HIP_CHECK(call)                                            \
  do {                                                                      \
    const hipError_t hip_check_status = (call);                             \
    if (hip_check_status != hipSuccess) {                                   \
      throw std::runtime_error(std::string("HIP error in ") + __FILE__ +    \
                               ":" + std::to_string(__LINE__) + " (" #call \
                               "): " + hipGetErrorString(hip_check_status)); \
    }                                                                       \
  } while (0)

namespace gufo::models::qwen3_reranker_8b {
namespace {

namespace gpu = GUFOEXT_Q8_NS::gpu;
using GUFOEXT_Q8_NS::Tensor;
using q8engine::DeviceType;
using q8engine::Role;

constexpr const char* kDeviceLostMessage =
    "qwen3-reranker-8b (q8_0): GPU device lost; restart the service";

using Clock = std::chrono::steady_clock;

double Seconds(Clock::time_point since) {
  return std::chrono::duration<double>(Clock::now() - since).count();
}

// Cleanup must not throw while another GPU failure is unwinding. Local copy
// of Gufo's gufo::hip::LogCleanupError (v0.41.0 06aea4c2,
// src/runtime/hip/hip_utils.hpp, MIT, gufo contributors), as in the donor.
void LogCleanupError(hipError_t error) noexcept {
  if (error != hipSuccess) {
    std::fprintf(stderr, "qwen3-reranker-8b (q8_0): HIP cleanup failed: %s\n",
                 hipGetErrorString(error));
  }
}

// Coarse-grain managed memory (local copy of Gufo's
// gufo::hip::AllocateManaged, v0.41.0 06aea4c2,
// src/runtime/hip/managed_alloc.hpp, MIT, gufo contributors), as in the donor.
hipError_t AllocateManaged(void** pointer, std::size_t bytes) {
  const hipError_t status =
      hipMallocManaged(pointer, bytes, hipMemAttachGlobal);
  if (status != hipSuccess || pointer == nullptr || *pointer == nullptr ||
      bytes == 0) {
    return status;
  }
  if (hipMemAdvise(*pointer, bytes, hipMemAdviseSetCoarseGrain, 0) !=
      hipSuccess) {
    (void)hipGetLastError();  // sticky; cleared so later calls do not see it
  }
  return hipSuccess;
}

// Owning device allocation: hipMalloc, or managed memory when the device heap
// is full (both are the same DRAM on gfx1151). From the donor.
class DeviceBuffer {
public:
  DeviceBuffer() = default;
  DeviceBuffer(std::size_t bytes, bool* managed) : bytes_(bytes) {
    if (bytes == 0)
      return;
    hipError_t status = hipMalloc(&data_, bytes);
    if (status == hipErrorOutOfMemory) {
      (void)hipGetLastError();
      status = AllocateManaged(&data_, bytes);
      if (status == hipSuccess && managed != nullptr)
        *managed = true;
    }
    if (status != hipSuccess) {
      data_ = nullptr;
      throw std::runtime_error("cannot allocate " + std::to_string(bytes) +
                               " device bytes: " + hipGetErrorString(status));
    }
  }
  ~DeviceBuffer() {
    if (data_ != nullptr)
      LogCleanupError(hipFree(data_));
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        bytes_(std::exchange(other.bytes_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      if (data_ != nullptr)
        LogCleanupError(hipFree(data_));
      data_ = std::exchange(other.data_, nullptr);
      bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
  }
  template<typename T = void>
  [[nodiscard]] T* get() const {
    return static_cast<T*>(data_);
  }
  [[nodiscard]] std::size_t bytes() const { return bytes_; }

private:
  void* data_{nullptr};
  std::size_t bytes_{0};
};

gufo::core::GgmlType ToGgml(DeviceType type) {
  switch (type) {
    case DeviceType::kQ8_0:
      return gufo::core::GgmlType::kQ8_0;
    case DeviceType::kBF16:
      return gufo::core::GgmlType::kBF16;
    case DeviceType::kF32:
      break;
  }
  return gufo::core::GgmlType::kF32;
}

}  // namespace

struct Q8Engine::Impl {
  ModelConfig cfg;
  Q8EngineOptions opts;
  Q8LoadReport report;
  hipStream_t stream{nullptr};
  int capacity{0};      // rows the scratch holds
  int batch_tokens{0};  // tokens per device batch (<= capacity)

  // Weights: one device buffer per tensor, bound as views.
  struct Layer {
    Tensor in_norm, q, k, v, q_norm, k_norm, o, post_norm, gate, up, down;
  };
  std::vector<DeviceBuffer> weight_buffers;
  Tensor embed, final_norm;
  std::vector<Layer> layers;
  // lm_head.weight rows kYesId and kNoId, widened to FP32 (host).
  std::vector<float> head_yes, head_no;

  // Scratch for `capacity` rows.
  DeviceBuffer ids, positions, last_rows;
  DeviceBuffer state, normed, q, k, v, ctx, attn_out, ffn_out;
  DeviceBuffer k16, v16, hidden, up_scratch;
  DeviceBuffer quantized, row_max, partial, tickets, attn_scratch;
  DeviceBuffer frequencies, pooled;
  // Target of the device probe that runs after a failed batch.
  DeviceBuffer probe;
  std::atomic<bool> lost{false};

  // Host staging for the per-batch uploads; asynchronous copies read them
  // until the stream is synchronized.
  std::vector<std::uint32_t> host_ids, host_positions, host_last;
  std::vector<float> host_pooled;

  ~Impl() {
    if (stream != nullptr) {
      LogCleanupError(hipStreamSynchronize(stream));
      LogCleanupError(hipStreamDestroy(stream));
    }
  }

  DeviceBuffer Alloc(std::size_t bytes) {
    return DeviceBuffer(bytes, &report.managed_fallback);
  }

  Tensor* Slot(const q8engine::TensorSpec& s);
  std::unique_ptr<q8engine::WeightLoader> Open(const std::string& dir);
  void Upload(q8engine::WeightLoader& loader);
  void Allocate();
  void Warmup();
  Status Run(const std::vector<const std::vector<std::int32_t>*>& sequences,
             PairScore* out, const std::function<bool()>& cancelled);
  [[nodiscard]] bool DeviceUsable();
};

Tensor* Q8Engine::Impl::Slot(const q8engine::TensorSpec& s) {
  if (s.role == Role::kEmbed)
    return &embed;
  if (s.role == Role::kFinalNorm)
    return &final_norm;
  Layer& l = layers.at(static_cast<std::size_t>(s.layer));
  switch (s.role) {
    case Role::kInputNorm:
      return &l.in_norm;
    case Role::kQ:
      return &l.q;
    case Role::kK:
      return &l.k;
    case Role::kV:
      return &l.v;
    case Role::kQNorm:
      return &l.q_norm;
    case Role::kKNorm:
      return &l.k_norm;
    case Role::kO:
      return &l.o;
    case Role::kPostNorm:
      return &l.post_norm;
    case Role::kGate:
      return &l.gate;
    case Role::kUp:
      return &l.up;
    case Role::kDown:
      return &l.down;
    case Role::kEmbed:
    case Role::kFinalNorm:
      break;
  }
  throw std::logic_error("tensor " + s.name + " has no slot");
}

// Everything that can refuse the directory, before any device call: the
// config's shape, the yes/no ids, then (WeightLoader) every tensor BF16,
// present and of its shape. Also reads the two head rows.
std::unique_ptr<q8engine::WeightLoader> Q8Engine::Impl::Open(
    const std::string& dir) {
  std::string error;
  if (!ReadModelConfig(dir, &cfg, &error))
    throw std::runtime_error(error);
  if (!SupportedShape(cfg, &error))
    throw std::runtime_error(error);
  int yes = shape::kYesId, no = shape::kNoId;
  bool present = false;
  if (!ReadLogitScoreIds(dir, &yes, &no, &present, &error))
    throw std::runtime_error(error);
  if (yes != shape::kYesId || no != shape::kNoId)
    throw std::runtime_error("1_LogitScore/config.json names token ids " +
                             std::to_string(yes) + " / " + std::to_string(no) +
                             "; this engine reads 9693 (yes) / 2152 (no)");
  auto loader = std::make_unique<q8engine::WeightLoader>(
      dir, cfg, opts.quantize_threads);
  loader->HeadRows(shape::kYesId, shape::kNoId, &head_yes, &head_no);
  report.quantize_threads = loader->threads();
  return loader;
}

// One tensor at a time: read (and quantize) on the host, allocate, copy, drop
// the host bytes.
void Q8Engine::Impl::Upload(q8engine::WeightLoader& loader) {
  const double read_before = loader.read_seconds();
  layers.resize(static_cast<std::size_t>(cfg.layers));
  weight_buffers.reserve(loader.plan().size());
  q8engine::HostTensor host;
  for (const q8engine::TensorSpec& spec : loader.plan()) {
    loader.Load(spec, &host);
    const auto copied = Clock::now();
    DeviceBuffer buffer = Alloc(host.bytes.size());
    QRR8B_Q8_HIP_CHECK(hipMemcpy(buffer.get(), host.bytes.data(),
                                 host.bytes.size(), hipMemcpyHostToDevice));
    report.upload_seconds += Seconds(copied);
    report.weight_bytes += host.bytes.size();
    Tensor& tensor = *Slot(spec);
    tensor.data = buffer.get();
    tensor.type = ToGgml(host.type);
    tensor.cols = host.cols;
    tensor.rows = host.rows;
    tensor.bytes = host.bytes.size();
    weight_buffers.push_back(std::move(buffer));
    // The embedding table (1.2 GB) is the only large host buffer; release it
    // rather than keep its capacity for the rest of the load.
    if (host.bytes.capacity() > (std::size_t{1} << 28))
      std::vector<char>().swap(host.bytes);
  }
  report.read_seconds = loader.read_seconds() - read_before;
  report.quantize_seconds = loader.quantize_seconds();
  if (report.weight_bytes != q8engine::WeightBytes(cfg))
    throw std::logic_error("uploaded " + std::to_string(report.weight_bytes) +
                           " weight bytes, the plan has " +
                           std::to_string(q8engine::WeightBytes(cfg)));
}

void Q8Engine::Impl::Allocate() {
  const std::size_t rows = static_cast<std::size_t>(capacity);
  const std::size_t hidden_width = static_cast<std::size_t>(cfg.hidden);
  const std::size_t ffn_width = static_cast<std::size_t>(cfg.inter);
  const std::size_t q_width =
      static_cast<std::size_t>(cfg.heads) * static_cast<std::size_t>(cfg.head_dim);
  const std::size_t kv_width = static_cast<std::size_t>(cfg.kv_heads) *
                               static_cast<std::size_t>(cfg.head_dim);
  const std::size_t f32 = sizeof(float);
  const auto scratch = [&](std::size_t bytes) {
    report.scratch_bytes += bytes;
    return Alloc(bytes);
  };
  ids = scratch(rows * sizeof(std::uint32_t));
  positions = scratch(rows * sizeof(std::uint32_t));
  last_rows = scratch(rows * sizeof(std::uint32_t));
  state = scratch(rows * hidden_width * f32);
  normed = scratch(rows * hidden_width * f32);
  q = scratch(rows * q_width * f32);
  k = scratch(rows * kv_width * f32);
  v = scratch(rows * kv_width * f32);
  ctx = scratch(rows * q_width * f32);
  attn_out = scratch(rows * hidden_width * f32);
  ffn_out = scratch(rows * hidden_width * f32);
  k16 = scratch(rows * kv_width * sizeof(gpu::Half));
  v16 = scratch(rows * kv_width * sizeof(gpu::Half));
  hidden = scratch(rows * ffn_width * f32);
  up_scratch = scratch(rows * ffn_width * f32);
  // The widest input a projection may split is the FFN down input.
  quantized = scratch(gpu::DenseWorkspaceBytes(rows, ffn_width));
  row_max = scratch(rows * sizeof(unsigned));
  partial = scratch(gpu::SplitPartialBytes());
  tickets = scratch(gpu::kMaxSplitUnits * sizeof(unsigned));
  report.attention_scratch_bytes = gpu::AttentionScratchBytes(
      cfg.heads, cfg.head_dim, capacity, capacity);
  attn_scratch = scratch(report.attention_scratch_bytes);
  frequencies = scratch(static_cast<std::size_t>(cfg.head_dim) / 2 * f32);
  pooled = scratch(rows * hidden_width * f32);
  probe = scratch(sizeof(std::uint32_t));
  QRR8B_Q8_HIP_CHECK(
      hipMemsetAsync(tickets.get(), 0, tickets.bytes(), stream));
  gpu::RopeFrequencies(frequencies.get<float>(), cfg.head_dim,
                       static_cast<float>(cfg.rope_theta), stream);
  QRR8B_Q8_HIP_CHECK(hipStreamSynchronize(stream));
  report.batch_tokens = rows;
}

void Q8Engine::Impl::Warmup() {
  // One batch per projection path: one row (GEMV and decode attention), a few
  // rows (the FP32 small-batch GEMM) and a prompt (matrix cores).
  for (const std::size_t length :
       {std::size_t(1), std::size_t(7), std::size_t(64)}) {
    const std::vector<std::int32_t> tokens(length, 220);
    PairScore ignored[1];
    (void)Run({&tokens}, ignored, nullptr);
  }
}

Status Q8Engine::Impl::Run(
    const std::vector<const std::vector<std::int32_t>*>& sequences,
    PairScore* out, const std::function<bool()>& cancelled) {
  const std::size_t count = sequences.size();
  if (count == 0)
    return Status::kOk;
  host_ids.clear();
  host_positions.clear();
  host_last.clear();
  std::vector<std::size_t> starts;
  starts.reserve(count);
  // The ids are run exactly as given (no token is added or removed): the
  // score is read at each sequence's last row.
  for (const auto* sequence : sequences) {
    const std::size_t length = sequence->size();
    if (length == 0 || length > static_cast<std::size_t>(capacity))
      throw std::invalid_argument("a sequence must have 1 to " +
                                  std::to_string(capacity) + " tokens");
    starts.push_back(host_ids.size());
    for (std::size_t p = 0; p < length; ++p) {
      const std::int32_t id = (*sequence)[p];
      if (id < 0 || id >= cfg.vocab)
        throw std::invalid_argument("token id " + std::to_string(id) +
                                    " is outside the vocabulary");
      host_ids.push_back(static_cast<std::uint32_t>(id));
      host_positions.push_back(static_cast<std::uint32_t>(p));
    }
    host_last.push_back(static_cast<std::uint32_t>(host_ids.size() - 1));
  }
  const std::size_t n_rows = host_ids.size();
  if (n_rows > static_cast<std::size_t>(capacity))
    throw std::invalid_argument("batch of " + std::to_string(n_rows) +
                                " tokens exceeds the " +
                                std::to_string(capacity) + "-token scratch");
  const int n = static_cast<int>(n_rows);
  hipStream_t s = stream;
  QRR8B_Q8_HIP_CHECK(hipMemcpyAsync(ids.get(), host_ids.data(), n_rows * 4,
                                    hipMemcpyHostToDevice, s));
  QRR8B_Q8_HIP_CHECK(hipMemcpyAsync(positions.get(), host_positions.data(),
                                    n_rows * 4, hipMemcpyHostToDevice, s));
  QRR8B_Q8_HIP_CHECK(hipMemcpyAsync(last_rows.get(), host_last.data(),
                                    count * 4, hipMemcpyHostToDevice, s));

  const int H = cfg.hidden, heads = cfg.heads, kv_heads = cfg.kv_heads,
            D = cfg.head_dim;
  const float eps = cfg.eps;
  const std::size_t q_stride = static_cast<std::size_t>(heads) * D,
                    kv_stride = static_cast<std::size_t>(kv_heads) * D;
  float* x = state.get<float>();
  float* z = normed.get<float>();
  float* qf = q.get<float>();
  float* kf = k.get<float>();
  float* vf = v.get<float>();
  float* cf = ctx.get<float>();
  float* af = attn_out.get<float>();
  float* ff = ffn_out.get<float>();
  auto* k16p = k16.get<gpu::Half>();
  auto* v16p = v16.get<gpu::Half>();
  const gpu::DenseWorkspace ws{quantized.get(), row_max.get<unsigned>(),
                               partial.get<float>(), tickets.get<unsigned>()};
  const int nl = opts.layers > 0 ? std::min(opts.layers, cfg.layers)
                                 : cfg.layers;

  gpu::Embed(embed, ids.get<std::uint32_t>(), x, n, s);
  const float* branch = nullptr;
  for (int l = 0; l < nl; ++l) {
    if (cancelled) {
      QRR8B_Q8_HIP_CHECK(hipStreamSynchronize(s));
      if (cancelled())
        return Status::kCancelled;
    }
    const Layer& layer = layers[static_cast<std::size_t>(l)];
    // Attention block: x += previous FFN output, z = input_norm(x).
    const gpu::Output qkv[] = {{&layer.q, qf}, {&layer.k, kf}, {&layer.v, vf}};
    const bool split = gpu::SharesSplit(qkv, n, ws);
    if (!gpu::ResidualNorm(branch, nullptr, x, &layer.in_norm, z, n, H, eps,
                           split, s, ws)) {
      throw std::runtime_error("unsupported hidden width");
    }
    gpu::Project(qkv, z, n, s, ws, split);
    gpu::PromptHeads(qf, kf, vf, static_cast<const float*>(layer.q_norm.data),
                     static_cast<const float*>(layer.k_norm.data),
                     frequencies.get<float>(), positions.get<std::uint32_t>(),
                     k16p, v16p, n, heads, kv_heads, D, eps, s);
    // Causal attention within each sequence of the packed batch.
    for (std::size_t j = 0; j < count; ++j) {
      const std::size_t t0 = starts[j];
      const int length = static_cast<int>(sequences[j]->size());
      gpu::Attention(qf + t0 * q_stride, k16p + t0 * kv_stride,
                     v16p + t0 * kv_stride, nullptr, k16p + t0 * kv_stride,
                     v16p + t0 * kv_stride, cf + t0 * q_stride, length, heads,
                     kv_heads, D, 0, length, 0, s, attn_scratch.get<float>());
    }
    const gpu::Output output[] = {{&layer.o, af}};
    gpu::Project(output, cf, n, s, ws);
    // FFN block: x += attention output, z = post_attention_norm(x).
    const gpu::Output gate_up[] = {{&layer.gate, hidden.get<float>()},
                                   {&layer.up, nullptr}};
    const bool split2 = gpu::SharesSplit(gate_up, n, ws);
    gpu::ResidualNorm(af, nullptr, x, &layer.post_norm, z, n, H, eps, split2,
                      s, ws);
    gpu::ProjectFfn(layer.gate, layer.up, layer.down, z, hidden.get<float>(),
                    up_scratch.get<float>(), ff, n, s, ws, split2, nullptr);
    branch = ff;
    // A failed launch of this layer (kernels run asynchronously), read and
    // cleared so the next request does not inherit it.
    QRR8B_Q8_HIP_CHECK(hipGetLastError());
  }
  // x += last FFN output, z = final_norm(x); the last row of each sequence.
  gpu::ResidualNorm(branch, nullptr, x, &final_norm, z, n, H, eps, false, s,
                    ws);
  gpu::GatherRows(z, last_rows.get<std::uint32_t>(), pooled.get<float>(),
                  static_cast<int>(count), H, s);
  QRR8B_Q8_HIP_CHECK(hipGetLastError());
  host_pooled.resize(count * static_cast<std::size_t>(H));
  QRR8B_Q8_HIP_CHECK(hipMemcpyAsync(host_pooled.data(), pooled.get(),
                                    host_pooled.size() * sizeof(float),
                                    hipMemcpyDeviceToHost, s));
  QRR8B_Q8_HIP_CHECK(hipStreamSynchronize(s));
  // The yes/no head on the host: FP32 rows and weights, the dot products
  // accumulated in double, each rounded once to FP32. No L2 normalization.
  for (std::size_t j = 0; j < count; ++j) {
    const float* row = host_pooled.data() + j * static_cast<std::size_t>(H);
    double yes = 0.0, no = 0.0;
    for (int i = 0; i < H; ++i) {
      yes += static_cast<double>(row[i]) * head_yes[static_cast<std::size_t>(i)];
      no += static_cast<double>(row[i]) * head_no[static_cast<std::size_t>(i)];
    }
    out[j].l_yes = static_cast<float>(yes);
    out[j].l_no = static_cast<float>(no);
    out[j].margin = static_cast<float>(yes - no);
  }
  return Status::kOk;
}

bool Q8Engine::Impl::DeviceUsable() {
  (void)hipGetLastError();
  return hipMemsetAsync(probe.get(), 0, probe.bytes(), stream) == hipSuccess &&
         hipStreamSynchronize(stream) == hipSuccess;
}

Q8Engine::Q8Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Q8Engine::~Q8Engine() = default;

std::unique_ptr<Q8Engine> Q8Engine::Create(const std::string& model_dir,
                                           const Q8EngineOptions& opts,
                                           std::string* err) {
  auto impl = std::make_unique<Impl>();
  impl->opts = opts;
  impl->opts.max_pair_tokens =
      std::clamp(opts.max_pair_tokens, 1, kQ8MaxPairTokens);
  impl->opts.quantize_threads = std::clamp(opts.quantize_threads, 1U, 8U);
  impl->capacity = std::max(kQ8MinBatchTokens, impl->opts.max_pair_tokens);
  impl->batch_tokens = impl->capacity;
  const auto started = Clock::now();
  try {
    auto loader = impl->Open(model_dir);
    impl->report.open_seconds = Seconds(started);
    QRR8B_Q8_HIP_CHECK(
        hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking));
    impl->Upload(*loader);
    loader.reset();  // closes the shards
    const auto allocated = Clock::now();
    impl->Allocate();
    impl->report.scratch_seconds = Seconds(allocated);
    const auto warm = Clock::now();
    impl->Warmup();
    impl->report.warmup_seconds = Seconds(warm);
    impl->report.total_seconds = Seconds(started);
    return std::unique_ptr<Q8Engine>(new Q8Engine(std::move(impl)));
  } catch (const std::exception& failure) {
    if (impl->stream != nullptr)
      LogCleanupError(hipStreamSynchronize(impl->stream));
    if (err != nullptr)
      *err = std::string("qwen3-reranker-8b (q8_0): ") + failure.what();
    return nullptr;
  }
}

Status Q8Engine::Score(const std::vector<std::vector<std::int32_t>>& seqs,
                       const std::function<bool()>& cancelled,
                       std::vector<PairScore>* out, std::string* err,
                       std::size_t shared_prefix) {
  (void)shared_prefix;  // every pair runs in full
  Impl& m = *impl_;
  if (m.lost.load(std::memory_order_acquire)) {
    if (err != nullptr)
      *err = kDeviceLostMessage;
    return Status::kDeviceLost;
  }
  out->assign(seqs.size(), PairScore{});
  std::vector<std::size_t> lengths(seqs.size());
  for (std::size_t i = 0; i < seqs.size(); ++i) {
    if (seqs[i].empty()) {
      if (err != nullptr)
        *err = "empty sequence at index " + std::to_string(i);
      return Status::kInvalid;
    }
    if (seqs[i].size() > static_cast<std::size_t>(m.opts.max_pair_tokens)) {
      if (err != nullptr)
        *err = "sequence " + std::to_string(i) + " has " +
               std::to_string(seqs[i].size()) +
               " tokens; the Q8_0 engine scores at most " +
               std::to_string(m.opts.max_pair_tokens) + " per pair";
      return Status::kInvalid;
    }
    for (const std::int32_t id : seqs[i]) {
      if (id < 0 || id >= m.cfg.vocab) {
        if (err != nullptr)
          *err = "token id out of range in sequence " + std::to_string(i);
        return Status::kInvalid;
      }
    }
    lengths[i] = seqs[i].size();
  }
  std::size_t begin = 0;
  for (const std::size_t end : q8engine::PackBatches(
           lengths, static_cast<std::size_t>(m.batch_tokens))) {
    if (cancelled && cancelled())
      return Status::kCancelled;
    std::vector<const std::vector<std::int32_t>*> batch;
    for (std::size_t i = begin; i < end; ++i)
      batch.push_back(&seqs[i]);
    Status st = Status::kOk;
    try {
      st = m.Run(batch, out->data() + begin, cancelled);
    } catch (const std::invalid_argument& e) {
      LogCleanupError(hipStreamSynchronize(m.stream));
      if (err != nullptr)
        *err = e.what();
      return Status::kInvalid;
    } catch (const std::exception& e) {
      // Kernels of the failed batch may still be queued and read the staging
      // the next batch overwrites; drain the stream first (donor OnDevice).
      LogCleanupError(hipStreamSynchronize(m.stream));
      if (!m.DeviceUsable()) {
        m.lost.store(true, std::memory_order_release);
        if (err != nullptr)
          *err = std::string(kDeviceLostMessage) + ": " + e.what();
        return Status::kDeviceLost;
      }
      if (err != nullptr)
        *err = std::string("qwen3-reranker-8b (q8_0): ") + e.what();
      return Status::kFailed;
    }
    if (st != Status::kOk)
      return st;
    begin = end;
  }
  return Status::kOk;
}

std::size_t Q8Engine::Boundary(const std::vector<std::int32_t>& ids) const {
  (void)ids;
  return 0;
}

void Q8Engine::SetBatchTokens(int tokens) {
  impl_->batch_tokens = std::clamp(tokens, 1, impl_->capacity);
}
int Q8Engine::batch_tokens() const {
  return impl_->batch_tokens;
}
int Q8Engine::max_pair_tokens() const {
  return impl_->opts.max_pair_tokens;
}
const ModelConfig& Q8Engine::config() const {
  return impl_->cfg;
}
const Q8EngineOptions& Q8Engine::options() const {
  return impl_->opts;
}
const Q8LoadReport& Q8Engine::load_report() const {
  return impl_->report;
}
std::size_t Q8Engine::DeviceBytes() const {
  return impl_->report.weight_bytes + impl_->report.scratch_bytes;
}
std::size_t Q8Engine::WeightBytes() const {
  return impl_->report.weight_bytes;
}
bool Q8Engine::device_lost() const {
  return impl_->lost.load(std::memory_order_acquire);
}

}  // namespace gufo::models::qwen3_reranker_8b
