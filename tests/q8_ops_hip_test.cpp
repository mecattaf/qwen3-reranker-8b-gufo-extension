// SPDX-License-Identifier: MIT
// Device test of the shared Q8_0 kernels (src/q8/ops.hip): the Dense and
// Project cases of the Qwen3-Embedding-8B extension's ops_hip_test.cpp
// (0b2f6e0, itself from gufo-org/lfm3-gufo-extension 23efc07, MIT) on Q8_0
// tensors, plus the four trunk shapes of the 8B Qwen3 models at
// n = 1, 8, 31, 32, 257, 1024 against a CPU double dot of the dequantized
// weights. Needs a HIP device (exit 77 without one). Tolerance as the donor's:
// 1e-5 of sum |w x| of each product.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/q8/ops.hpp"
#include "src/q8/q8_quantize.hpp"

namespace g = GUFOEXT_Q8_NS::gpu;
namespace q = GUFOEXT_Q8_NS;
using GUFOEXT_Q8_NS::Tensor;

namespace {

int failures = 0;

void Check(hipError_t e) {
  if (e != hipSuccess) {
    throw std::runtime_error(hipGetErrorString(e));
  }
}

template<typename T = float>
struct Buffer {
  T* p{};
  std::size_t n{};
  explicit Buffer(std::size_t count) : n(count) {
    Check(hipMalloc(&p, std::max<std::size_t>(count, 1) * sizeof(T)));
    Check(hipMemset(p, 0, std::max<std::size_t>(count, 1) * sizeof(T)));
  }
  explicit Buffer(const std::vector<T>& x) : Buffer(x.size()) {
    Check(hipMemcpy(p, x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice));
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { (void)hipFree(p); }
  std::vector<T> Read() const {
    std::vector<T> x(n);
    Check(hipMemcpy(x.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return x;
  }
};

std::vector<float> Data(std::size_t n, float scale, unsigned seed) {
  std::vector<float> x(n);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = scale * std::sin(float(i) * 0.73F + float(seed) * 1.3F);
  }
  return x;
}

void Report(const std::string& what, double worst, double limit) {
  const bool ok = std::isfinite(worst) && worst <= limit;
  std::cout << (ok ? "ok   " : "FAIL ") << what << ": worst " << worst
            << " (limit " << limit << ")\n";
  if (!ok) {
    ++failures;
  }
}

/// Synthetic Q8_0 weights [M][K] with the scale range of the real model.
std::vector<gufo::quant::block_q8_0> Q8Weights(int M, int K, unsigned seed) {
  std::vector<gufo::quant::block_q8_0> w(std::size_t(M) * K / 32);
  std::mt19937 rng(seed);
  for (auto& block : w) {
    block.d = static_cast<std::uint16_t>(0x1c00 + rng() % 0x0800);
    for (auto& q : block.qs) {
      q = static_cast<std::int8_t>(int(rng() % 255) - 127);
    }
  }
  return w;
}

struct DeviceQ8 {
  Buffer<std::uint8_t> bytes;
  Tensor tensor;
  DeviceQ8(const std::vector<gufo::quant::block_q8_0>& w, int M, int K)
      : bytes(w.size() * sizeof(w[0])) {
    Check(hipMemcpy(bytes.p, w.data(), bytes.n, hipMemcpyHostToDevice));
    tensor = Tensor{bytes.p, gufo::core::GgmlType::kQ8_0, std::uint32_t(K),
                    std::uint32_t(M), bytes.n};
  }
};

/// Rows of out = W x, checked on every `step`-th weight row, with an error
/// bound relative to sum |w x| of each product.
double ProjectionError(const std::vector<gufo::quant::block_q8_0>& w,
                       const std::vector<float>& x, const std::vector<float>& y,
                       int n, int M, int K, int step) {
  double worst = 0;
  for (int t = 0; t < n; ++t) {
    for (int m = 0; m < M; m += step) {
      double sum = 0, magnitude = 0;
      for (int b = 0; b < K / 32; ++b) {
        const auto& block = w[std::size_t(m) * (K / 32) + b];
        const double d = gufo::quant::Fp16ToFloat(block.d);
        for (int j = 0; j < 32; ++j) {
          const double term = d * block.qs[j] * x[std::size_t(t) * K + b * 32 + j];
          sum += term;
          magnitude += std::abs(term);
        }
      }
      const double error =
          std::abs(y[std::size_t(t) * M + m] - sum) / (magnitude + 1e-30);
      worst = std::max(worst, error);
    }
  }
  return worst;
}

void Projection(int n, int M, int K, int step) {
  const auto w = Q8Weights(M, K, unsigned(M + K));
  const auto x = Data(std::size_t(n) * K, 0.9F, unsigned(n));
  DeviceQ8 dw(w, M, K);
  Buffer<float> dx(x), out(std::size_t(n) * M);
  Buffer<std::uint8_t> quant(g::DenseWorkspaceBytes(n, K));
  Buffer<float> partial(g::SplitPartialBytes() / 4);
  Buffer<unsigned> tickets(g::kMaxSplitUnits);
  g::Dense(dw.tensor, dx.p, out.p, n, nullptr,
           {quant.p, nullptr, partial.p, tickets.p});
  Check(hipDeviceSynchronize());
  Report("Dense Q8_0 n=" + std::to_string(n) + " M=" + std::to_string(M) +
             " K=" + std::to_string(K) + " (relative to sum|wx|)",
         ProjectionError(w, x, out.Read(), n, M, K, step), 1e-5);
}

// q, k, v projections of one input in one launch, as the forward pass does.
void ProjectQkv(int n) {
  constexpr int K = 4096;
  const int rows[] = {4096, 1024, 1024};
  std::vector<std::vector<gufo::quant::block_q8_0>> w;
  for (int i = 0; i < 3; ++i) {
    w.push_back(Q8Weights(rows[i], K, unsigned(100 + i)));
  }
  DeviceQ8 dq(w[0], rows[0], K), dk(w[1], rows[1], K), dv(w[2], rows[2], K);
  const auto x = Data(std::size_t(n) * K, 0.5F, 7);
  Buffer<float> dx(x), oq(std::size_t(n) * rows[0]), ok(std::size_t(n) * rows[1]),
      ov(std::size_t(n) * rows[2]);
  Buffer<std::uint8_t> quant(g::DenseWorkspaceBytes(n, K));
  Buffer<float> partial(g::SplitPartialBytes() / 4);
  Buffer<unsigned> tickets(g::kMaxSplitUnits);
  const g::Output outputs[] = {{&dq.tensor, oq.p}, {&dk.tensor, ok.p},
                               {&dv.tensor, ov.p}};
  g::Project(outputs, dx.p, n, nullptr, {quant.p, nullptr, partial.p, tickets.p});
  Check(hipDeviceSynchronize());
  double worst = 0;
  const Buffer<float>* outs[] = {&oq, &ok, &ov};
  for (int i = 0; i < 3; ++i) {
    worst = std::max(worst, ProjectionError(w[i], x, outs[i]->Read(), n,
                                            rows[i], K, 61));
  }
  Report("Project q/k/v n=" + std::to_string(n) + " (relative to sum|wx|)",
         worst, 1e-5);
}

// down(silu(gate x) * up x), the fused FFN.
void Ffn(int n) {
  constexpr int H = 4096, F = 12288;
  const auto wg = Q8Weights(F, H, 11), wu = Q8Weights(F, H, 12),
             wd = Q8Weights(H, F, 13);
  DeviceQ8 dg(wg, F, H), du(wu, F, H), dd(wd, H, F);
  const auto x = Data(std::size_t(n) * H, 0.5F, 3);
  Buffer<float> dx(x), hidden(std::size_t(n) * F), up(std::size_t(n) * F),
      out(std::size_t(n) * H);
  Buffer<std::uint8_t> quant(g::DenseWorkspaceBytes(n, F));
  Buffer<unsigned> row_max(n);
  Buffer<float> partial(g::SplitPartialBytes() / 4);
  Buffer<unsigned> tickets(g::kMaxSplitUnits);
  g::ProjectFfn(dg.tensor, du.tensor, dd.tensor, dx.p, hidden.p, up.p, out.p, n,
                nullptr, {quant.p, row_max.p, partial.p, tickets.p});
  Check(hipDeviceSynchronize());
  const auto h = hidden.Read();
  const auto y = out.Read();
  // The activation: checked on sampled rows against FP64 gate/up.
  double worst_h = 0;
  for (int t = 0; t < n; t += std::max(1, n / 5)) {
    for (int m = 0; m < F; m += 97) {
      double gsum = 0, usum = 0, gmag = 0, umag = 0;
      for (int k = 0; k < H; ++k) {
        const auto& bg = wg[std::size_t(m) * (H / 32) + k / 32];
        const auto& bu = wu[std::size_t(m) * (H / 32) + k / 32];
        const double xv = x[std::size_t(t) * H + k];
        const double tg = gufo::quant::Fp16ToFloat(bg.d) * bg.qs[k % 32] * xv;
        const double tu = gufo::quant::Fp16ToFloat(bu.d) * bu.qs[k % 32] * xv;
        gsum += tg;
        usum += tu;
        gmag += std::abs(tg);
        umag += std::abs(tu);
      }
      const double want = gsum / (1 + std::exp(-gsum)) * usum;
      // d(silu(g) u) is bounded by (|u| + |g u|) times the input errors.
      const double bound =
          (std::abs(usum) * 1.2 * gmag + (std::abs(gsum) + 1) * umag) + 1e-30;
      worst_h = std::max(worst_h, std::abs(h[std::size_t(t) * F + m] - want) / bound);
    }
  }
  Report("ProjectFfn activation n=" + std::to_string(n) + " (relative)", worst_h,
         1e-5);
  // The down projection, from the GPU's own activation.
  Report("ProjectFfn down n=" + std::to_string(n) + " (relative to sum|wx|)",
         ProjectionError(wd, h, y, n, H, F, 41), 1e-5);
}

float Round16(float x) { return float(static_cast<_Float16>(x)); }

// Causal attention at position 0 of one sequence, 32 query heads over 8 KV
// heads, no gate; the cache pointers alias the chunk as the forward pass

// Weights made by the at-load quantizer from BF16-valued data, so the whole
// path is checked: quantizer bytes -> device kernels -> CPU double dot of the
// dequantized weights.
void Trunk(int n, int M, int K) {
  std::mt19937 rng(unsigned(M * 31 + K));
  std::normal_distribution<float> normal(0.F, 0.02F);
  std::vector<std::uint16_t> bf16(std::size_t(M) * K);
  for (auto& v : bf16) {
    v = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(normal(rng)) >> 16);
  }
  const std::size_t row_bytes = q::Q8RowBytes(K);
  std::vector<std::uint8_t> bytes(std::size_t(M) * row_bytes);
  q::QuantizeQ8MatrixFromBf16(bf16.data(), M, K, bytes.data(), 8);
  std::vector<float> dq(std::size_t(M) * K);
  q::DequantizeQ8Rows(bytes.data(), dq.size(), dq.data());
  const auto x = Data(std::size_t(n) * K, 0.9F, unsigned(n + M));
  Buffer<std::uint8_t> dw(bytes);
  const Tensor tensor{dw.p, gufo::core::GgmlType::kQ8_0, std::uint32_t(K),
                      std::uint32_t(M), bytes.size()};
  Buffer<float> dx(x), out(std::size_t(n) * M);
  Buffer<std::uint8_t> quant(g::DenseWorkspaceBytes(n, K));
  Buffer<float> partial(g::SplitPartialBytes() / 4);
  Buffer<unsigned> tickets(g::kMaxSplitUnits);
  g::Dense(tensor, dx.p, out.p, n, nullptr, {quant.p, nullptr, partial.p, tickets.p});
  Check(hipDeviceSynchronize());
  const auto y = out.Read();
  // Every token, a spread of output rows (all of them for the small cases).
  const int step = std::size_t(n) * M > (1U << 20) ? 61 : 1;
  double worst = 0;
  for (int t = 0; t < n; ++t) {
    for (int m = (t * 7) % step; m < M; m += step) {
      double sum = 0, magnitude = 0;
      for (int k = 0; k < K; ++k) {
        const double term = double(dq[std::size_t(m) * K + k]) * x[std::size_t(t) * K + k];
        sum += term;
        magnitude += std::abs(term);
      }
      worst = std::max(worst, std::abs(y[std::size_t(t) * M + m] - sum) / (magnitude + 1e-30));
    }
  }
  Report("Trunk Dense Q8_0 n=" + std::to_string(n) + " " + std::to_string(M) + "x" +
             std::to_string(K) + " (relative to sum|wx|)",
         worst, 1e-5);
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "q8_ops_hip_test: no HIP device; skipped\n";
    return 77;
  }
  hipDeviceProp_t props{};
  Check(hipGetDeviceProperties(&props, 0));
  std::cout << "q8_ops_hip_test on " << props.gcnArchName << "\n";
  try {
    for (const int n : {1, 7, 32, 64, 512}) {
      Projection(n, 1024, 4096, n >= 512 ? 7 : 1);
      Projection(n, 4096, 4096, n >= 64 ? 31 : 3);
      Projection(n, 4096, 12288, n >= 64 ? 61 : 7);
    }
    for (const int n : {1, 31, 64, 300}) {
      ProjectQkv(n);
    }
    for (const int n : {1, 7, 32, 100}) {
      Ffn(n);
    }
    const int shapes[][2] = {{4096, 4096}, {1024, 4096}, {12288, 4096}, {4096, 12288}};
    for (const auto& shape : shapes) {
      for (const int n : {1, 8, 31, 32, 257, 1024}) {
        Trunk(n, shape[0], shape[1]);
      }
    }
  } catch (const std::exception& failure) {
    std::cout << "FAIL q8_ops_hip_test: " << failure.what() << "\n";
    return 1;
  }
  std::cout << (failures == 0 ? "q8_ops_hip_test: all checks passed\n"
                              : "q8_ops_hip_test: " + std::to_string(failures) +
                                    " checks failed\n");
  return failures == 0 ? 0 : 1;
}
