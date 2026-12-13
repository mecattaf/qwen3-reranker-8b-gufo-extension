// CPU test of the Q8_0 engine's host side (src/q8/engine_q8_weights.hpp), on
// tiny synthetic safetensors checkpoints (no GPU, no model needed):
//
//  1. The load plan: the seven linears of every layer are Q8_0, the
//     embedding BF16, every norm F32; lm_head.weight is not uploaded; the
//     device-byte total equals the sum by hand.
//  2. WeightLoader::Load on a two-shard checkpoint: every Q8_0 tensor equals
//     QuantizeQ8Rows of its widened BF16 rows, row by row; the embedding table
//     is the file's BF16 bytes unchanged; every norm is the exact FP32
//     widening of its BF16 values; 1 and 8 quantizer threads give the same
//     bytes; HeadRows returns the exact widened lm_head rows.
//  3. Refusals before anything is loaded: any tensor not BF16 (also one the
//     engine never reads), a missing tensor, an unexpected shape, an input
//     width Q8_0 blocks cannot tile.
//  4. PackBatches: greedy whole-sequence batches within the token budget.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "src/config.hpp"
#include "src/q8/engine_q8_weights.hpp"
#include "src/q8/q8_quantize.hpp"
#include "src/weights_index.hpp"

using namespace gufo::models::qwen3_reranker_8b;
using namespace gufo::models::qwen3_reranker_8b::q8engine;
namespace fs = std::filesystem;

namespace {

int failures = 0;
void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}

// ---- synthetic checkpoints (the writer of tests/plan_test.cpp) --------------
struct FakeTensor {
  std::string name, dtype;
  std::vector<std::uint64_t> shape;
  std::vector<unsigned char> bytes;
};

std::uint16_t ToBf16(float f) {  // round to nearest even
  std::uint32_t u = std::bit_cast<std::uint32_t>(f);
  u += 0x7FFFU + ((u >> 16U) & 1U);
  return static_cast<std::uint16_t>(u >> 16U);
}
float FromBf16(std::uint16_t b) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16U);
}

// BF16 values from a normal distribution, with a zero first row (a block whose
// scale is 0) and a few large values (|x| near 3e4) and negative maxima.
FakeTensor Bf16Tensor(const std::string& name, std::vector<std::uint64_t> shape,
                      std::uint32_t seed) {
  FakeTensor t{name, "BF16", std::move(shape), {}};
  std::size_t n = 1;
  for (auto d : t.shape)
    n *= d;
  const std::size_t row = t.shape.back();
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0F, 0.05F);
  t.bytes.resize(n * 2);
  for (std::size_t i = 0; i < n; ++i) {
    float v = normal(rng);
    if (t.shape.size() == 2 && i < row)
      v = 0.0F;  // first row all zero
    else if (i % 97 == 13)
      v = -3.0e4F;  // a negative block maximum
    else if (i % 89 == 7)
      v = 2.9e4F;
    const std::uint16_t b = ToBf16(v);
    std::memcpy(t.bytes.data() + 2 * i, &b, 2);
  }
  return t;
}

FakeTensor F32Tensor(const std::string& name, std::vector<std::uint64_t> shape) {
  FakeTensor t{name, "F32", std::move(shape), {}};
  std::size_t n = 4;
  for (auto d : t.shape)
    n *= d;
  t.bytes.assign(n, 0);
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

ModelConfig Tiny() {
  ModelConfig c;
  c.layers = 2;
  c.hidden = 64;
  c.heads = 4;
  c.kv_heads = 2;
  c.head_dim = 16;
  c.inter = 96;
  c.vocab = 12;
  c.tied = false;
  return c;
}

// A complete checkpoint of `cfg` in two shards, every tensor BF16, plus
// `extra` tensors; `drop` names a tensor left out, `reshape` one written with
// its dimensions swapped. Returns the tensors by name.
std::map<std::string, FakeTensor> MakeCheckpoint(
    const fs::path& dir, const ModelConfig& cfg,
    const std::vector<FakeTensor>& extra = {}, const std::string& drop = "",
    const std::string& reshape = "") {
  fs::create_directories(dir);
  std::map<std::string, FakeTensor> all;
  std::vector<FakeTensor> s1, s2;
  std::vector<std::pair<std::string, std::string>> map;
  std::uint32_t seed = 1;
  const auto expected = ExpectedTensors(cfg);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const auto& [name, shape] = expected[i];
    if (name == drop)
      continue;
    std::vector<std::uint64_t> sh = shape;
    if (name == reshape && sh.size() == 2)
      std::swap(sh[0], sh[1]);
    FakeTensor t = Bf16Tensor(name, sh, seed++);
    (i % 2 ? s2 : s1).push_back(t);
    map.emplace_back(name, i % 2 ? "m-2.safetensors" : "m-1.safetensors");
    all.emplace(name, std::move(t));
  }
  for (const FakeTensor& t : extra) {
    s1.push_back(t);
    map.emplace_back(t.name, "m-1.safetensors");
  }
  WriteSafetensors(dir / "m-1.safetensors", s1);
  WriteSafetensors(dir / "m-2.safetensors", s2);
  WriteIndex(dir, map);
  return all;
}

// The reference: widen each BF16 row, then QuantizeQ8Rows row by row.
std::vector<char> ReferenceQ8(const FakeTensor& t) {
  const std::size_t rows = t.shape[0], cols = t.shape[1];
  const std::size_t row_bytes = cols / 32 * 34;
  std::vector<char> out(rows * row_bytes);
  std::vector<float> wide(cols);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < cols; ++c) {
      std::uint16_t b = 0;
      std::memcpy(&b, t.bytes.data() + 2 * (r * cols + c), 2);
      wide[c] = FromBf16(b);
    }
    GUFOEXT_Q8_NS::QuantizeQ8Rows(
        wide.data(), cols,
        reinterpret_cast<std::uint8_t*>(out.data() + r * row_bytes));
  }
  return out;
}

std::string Refusal(const fs::path& dir, const ModelConfig& cfg) {
  try {
    WeightLoader loader(dir.string(), cfg, 4);
  } catch (const std::exception& e) {
    return e.what();
  }
  return {};
}

void CheckPlan() {
  const ModelConfig c = Tiny();
  const auto plan = LoadPlan(c);
  Expect(plan.size() == 2 + 2 * 11,
         "plan: embedding, final norm and 11 tensors per layer");
  std::size_t q8 = 0, bf16 = 0, f32 = 0;
  bool head = false;
  for (const auto& s : plan) {
    q8 += s.type == DeviceType::kQ8_0;
    bf16 += s.type == DeviceType::kBF16;
    f32 += s.type == DeviceType::kF32;
    head = head || s.name == "lm_head.weight";
  }
  Expect(q8 == 14 && bf16 == 1 && f32 == 9,
         "plan: 7 Q8_0 linears per layer, the BF16 embedding, 9 F32 norms");
  Expect(!head, "plan: lm_head.weight is not uploaded");
  bool kinds = true;
  for (const auto& s : plan) {
    const bool linear = s.name.find("_proj.weight") != std::string::npos;
    kinds = kinds && linear == (s.type == DeviceType::kQ8_0);
    if (s.type == DeviceType::kBF16)
      kinds = kinds && s.name == "model.embed_tokens.weight" &&
              s.rows == 12 && s.cols == 64;
  }
  Expect(kinds, "plan: exactly the *_proj linears are Q8_0; the embedding is "
                "[vocab, hidden] BF16");
  // By hand: embedding 12x64 BF16, final norm 64 F32; per layer norms
  // (64 + 64 + 16 + 16) F32; q 64 rows, k and v 32, o 64 rows of 64 inputs
  // (2 blocks, 68 bytes); gate and up 96 rows of 64 inputs; down 64 rows of
  // 96 inputs (3 blocks, 102 bytes).
  const std::size_t by_hand =
      12 * 64 * 2 + 64 * 4 +
      2 * ((64 + 64 + 16 + 16) * 4 + (64 + 32 + 32 + 64) * 68 +
           (96 + 96) * 68 + 64 * 102);
  Expect(WeightBytes(c) == by_hand,
         "WeightBytes equals the sum by hand (" + std::to_string(by_hand) +
             ")");
  ModelConfig big;  // the shipped shape
  const std::size_t linears =
      36ULL * (4096ULL * 4096 * 2 + 1024ULL * 4096 * 2 + 12288ULL * 4096 * 3);
  const std::size_t big_bytes = linears / 32 * 34 + 151669ULL * 4096 * 2 +
                                4096ULL * 4 +
                                36ULL * (4096 * 2 + 128 * 2) * 4;
  Expect(WeightBytes(big) == big_bytes,
         "Qwen3-Reranker-8B: WeightBytes " + std::to_string(WeightBytes(big)) +
             " = Q8_0 linears + BF16 embedding + F32 norms");
  Expect(std::string(Name(DeviceType::kQ8_0)) == "Q8_0" &&
             std::string(Name(DeviceType::kBF16)) == "BF16" &&
             std::string(Name(DeviceType::kF32)) == "F32",
         "device type names");
}

void CheckLoad(const fs::path& base) {
  const ModelConfig c = Tiny();
  const fs::path dir = base / "ok";
  const auto tensors = MakeCheckpoint(dir, c);
  try {
    WeightLoader one(dir.string(), c, 1), eight(dir.string(), c, 8);
    Expect(one.threads() == 1 && eight.threads() == 8 &&
               WeightLoader(dir.string(), c, 64).threads() == 8 &&
               WeightLoader(dir.string(), c, 0).threads() == 1,
           "quantizer threads clamped to 1..8");
    bool q8_ok = true, threads_ok = true, embed_ok = false, norms_ok = true;
    std::size_t q8_count = 0, norm_count = 0, total = 0;
    for (const TensorSpec& spec : one.plan()) {
      HostTensor a, b;
      one.Load(spec, &a);
      eight.Load(spec, &b);
      total += a.bytes.size();
      const FakeTensor& t = tensors.at(spec.name);
      const bool shape_ok = a.type == spec.type && a.rows == spec.rows &&
                            a.cols == spec.cols &&
                            a.bytes.size() == DeviceBytes(spec);
      if (spec.type == DeviceType::kQ8_0) {
        ++q8_count;
        const auto ref = ReferenceQ8(t);
        const bool same = shape_ok && a.bytes == ref;
        if (!same)
          std::printf("      Q8_0 mismatch: %s\n", spec.name.c_str());
        q8_ok = q8_ok && same;
        threads_ok = threads_ok && a.bytes == b.bytes;
      } else if (spec.type == DeviceType::kBF16) {
        embed_ok = shape_ok && a.bytes.size() == t.bytes.size() &&
                   std::memcmp(a.bytes.data(), t.bytes.data(),
                               t.bytes.size()) == 0;
      } else {
        ++norm_count;
        bool exact = shape_ok && a.bytes.size() == t.bytes.size() * 2;
        for (std::size_t i = 0; exact && i < t.bytes.size() / 2; ++i) {
          std::uint16_t bf = 0;
          std::uint32_t got = 0;
          std::memcpy(&bf, t.bytes.data() + 2 * i, 2);
          std::memcpy(&got, a.bytes.data() + 4 * i, 4);
          exact = got == (static_cast<std::uint32_t>(bf) << 16U);
        }
        norms_ok = norms_ok && exact;
      }
    }
    Expect(q8_count == 14 && q8_ok,
           "every linear (14) equals QuantizeQ8Rows of its widened BF16 rows");
    Expect(threads_ok, "1 and 8 quantizer threads give the same Q8_0 bytes");
    Expect(embed_ok, "the embedding table is the file's BF16 bytes unchanged");
    Expect(norm_count == 9 && norms_ok,
           "every norm (9) is the exact FP32 widening of its BF16 values");
    Expect(total == WeightBytes(c), "loaded bytes equal WeightBytes");
    std::vector<float> yes, no;
    one.HeadRows(3, 7, &yes, &no);
    const FakeTensor& lm = tensors.at("lm_head.weight");
    bool head_ok = yes.size() == 64 && no.size() == 64;
    for (std::size_t i = 0; head_ok && i < 64; ++i) {
      std::uint16_t by = 0, bn = 0;
      std::memcpy(&by, lm.bytes.data() + 2 * (3 * 64 + i), 2);
      std::memcpy(&bn, lm.bytes.data() + 2 * (7 * 64 + i), 2);
      head_ok = std::bit_cast<std::uint32_t>(yes[i]) ==
                    (static_cast<std::uint32_t>(by) << 16U) &&
                std::bit_cast<std::uint32_t>(no[i]) ==
                    (static_cast<std::uint32_t>(bn) << 16U);
    }
    Expect(head_ok, "HeadRows: lm_head rows 3 and 7 widened exactly");
    bool threw = false;
    try {
      one.HeadRows(12, 0, &yes, &no);
    } catch (const std::exception&) {
      threw = true;
    }
    Expect(threw, "HeadRows refuses an id outside the vocabulary");
    // Tied: the rows come from the embedding.
    ModelConfig tied = c;
    tied.tied = true;
    WeightLoader tl(dir.string(), tied, 1);
    tl.HeadRows(5, 6, &yes, &no);
    const FakeTensor& em = tensors.at("model.embed_tokens.weight");
    std::uint16_t b0 = 0;
    std::memcpy(&b0, em.bytes.data() + 2 * (5 * 64), 2);
    Expect(std::bit_cast<std::uint32_t>(yes[0]) ==
               (static_cast<std::uint32_t>(b0) << 16U),
           "HeadRows of a tied config reads the embedding rows");
  } catch (const std::exception& e) {
    Expect(false, std::string("the tiny checkpoint loads: ") + e.what());
  }
}

void CheckRefusals(const fs::path& base) {
  const ModelConfig c = Tiny();
  {
    const fs::path dir = base / "f32-extra";
    MakeCheckpoint(dir, c, {F32Tensor("model.extra.bias", {4})});
    const std::string why = Refusal(dir, c);
    Expect(why.find("not BF16") != std::string::npos,
           "refuses a checkpoint with a tensor that is not BF16, even one "
           "never read (" + why + ")");
  }
  {
    const fs::path dir = base / "missing";
    MakeCheckpoint(dir, c, {}, "model.layers.1.mlp.down_proj.weight");
    const std::string why = Refusal(dir, c);
    Expect(why.find("missing tensor") != std::string::npos,
           "refuses a missing linear (" + why + ")");
  }
  {
    const fs::path dir = base / "shape";
    MakeCheckpoint(dir, c, {}, "", "model.layers.0.self_attn.k_proj.weight");
    const std::string why = Refusal(dir, c);
    Expect(why.find("unexpected shape") != std::string::npos,
           "refuses a linear of an unexpected shape (" + why + ")");
  }
  {
    ModelConfig narrow = c;  // hidden 48: q/k/v/gate/up inputs of 48 values
    narrow.hidden = 48;
    const fs::path dir = base / "narrow";
    MakeCheckpoint(dir, narrow);
    const std::string why = Refusal(dir, narrow);
    Expect(why.find("cannot tile") != std::string::npos,
           "refuses an input width that is not a multiple of 32 (" + why +
               ")");
  }
  {
    const fs::path dir = base / "empty";
    fs::create_directories(dir);
    Expect(!Refusal(dir, c).empty(), "refuses a directory without weights");
  }
}

void CheckBatches() {
  using V = std::vector<std::size_t>;
  Expect(PackBatches({5, 3, 4, 10, 1}, 8) == V{2, 3, 4, 5},
         "PackBatches: whole sequences in order within 8 tokens; a longer "
         "sequence runs alone");
  Expect(PackBatches({5, 3, 4, 10, 1}, 1) == V{1, 2, 3, 4, 5},
         "PackBatches: budget 1 runs every sequence alone");
  Expect(PackBatches({5, 3, 4}, 8192) == V{3},
         "PackBatches: everything in one batch when it fits");
  Expect(PackBatches({}, 8).empty(), "PackBatches: no sequences, no batches");
}

}  // namespace

int main() {
  std::printf("-- 1. load plan\n");
  CheckPlan();
  const fs::path base = fs::temp_directory_path() /
                        ("qwen3_reranker_8b_q8_weights_test_" +
                         std::to_string(std::random_device{}()));
  fs::create_directories(base);
  std::printf("-- 2. loader\n");
  CheckLoad(base);
  std::printf("-- 3. refusals\n");
  CheckRefusals(base);
  std::error_code ec;
  fs::remove_all(base, ec);
  std::printf("-- 4. batches\n");
  CheckBatches();
  std::printf("RESULT q8_weights_test %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
