#include "src/weights_index.hpp"

#include <array>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <gufo/ext/json.hpp>
#include <set>
#include <sstream>
#include <stdexcept>

namespace gufo::models::qwen3_reranker_8b {
namespace {

namespace fs = std::filesystem;

constexpr char kIndexName[] = "model.safetensors.index.json";
constexpr char kSingleName[] = "model.safetensors";

std::string ShapeText(const std::vector<std::uint64_t>& s) {
  std::string t = "[";
  for (std::size_t i = 0; i < s.size(); ++i)
    t += (i ? ", " : "") + std::to_string(s[i]);
  return t + "]";
}

// One header parse of one file: the core reader checks types, shapes, extents
// and tiling; the tensor bytes stay in the file.
safetensors::Header ReadHeader(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot open " + path);
  std::error_code ec;
  const std::uint64_t file_size = fs::file_size(path, ec);
  if (ec)
    throw std::runtime_error("cannot stat " + path);
  std::array<std::byte, safetensors::kLengthBytes> prefix{};
  f.read(reinterpret_cast<char*>(prefix.data()),
         static_cast<std::streamsize>(prefix.size()));
  if (!f)
    throw std::runtime_error("cannot read " + path);
  const std::uint64_t hlen = safetensors::HeaderLength(prefix, file_size);
  std::vector<std::byte> header_bytes(static_cast<std::size_t>(hlen));
  f.read(reinterpret_cast<char*>(header_bytes.data()),
         static_cast<std::streamsize>(hlen));
  if (!f)
    throw std::runtime_error("cannot read the header of " + path);
  try {
    return safetensors::ParseHeader(header_bytes, file_size);
  } catch (const std::exception& e) {
    throw std::runtime_error(path + ": " + e.what());
  }
}

bool PlainFileName(const std::string& n) {
  return !n.empty() && n.find('/') == std::string::npos &&
         n.find('\\') == std::string::npos && n != "." && n != "..";
}

}  // namespace

WeightsIndex WeightsIndex::Open(const std::string& dir) {
  WeightsIndex w;
  const fs::path root{dir};
  const fs::path index = root / kIndexName;
  std::error_code ec;
  // name -> shard file name, from the index (empty for a single file)
  std::map<std::string, std::string> placed;
  std::vector<std::string> shard_names;
  if (fs::is_regular_file(index, ec)) {
    w.sharded_ = true;
    std::ifstream f(index, std::ios::binary);
    if (!f)
      throw std::runtime_error("cannot open " + index.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    try {
      const json::Value v = json::parse(ss.str());
      const json::Value* map = v.find("weight_map");
      if (map == nullptr || !map->is_object() || map->members().empty())
        throw std::runtime_error("no weight_map");
      std::set<std::string> seen;
      for (const auto& kv : map->members()) {
        if (!kv.second.is_string() || !PlainFileName(kv.second.str()))
          throw std::runtime_error("tensor " + kv.first +
                                   " does not name a plain shard file name");
        placed[kv.first] = kv.second.str();
        if (seen.insert(kv.second.str()).second)
          shard_names.push_back(kv.second.str());
      }
    } catch (const std::exception& e) {
      throw std::runtime_error(index.string() + ": " + e.what());
    }
  } else {
    shard_names.push_back(kSingleName);
  }
  for (const std::string& shard : shard_names) {
    const std::string path = (root / shard).string();
    const safetensors::Header h = ReadHeader(path);
    w.files_.push_back(path);
    for (const safetensors::Tensor& t : h.tensors) {
      if (w.tensors_.count(t.name))
        throw std::runtime_error("tensor " + t.name + " is held by both " +
                                 w.tensors_[t.name].file + " and " + path);
      if (w.sharded_) {
        const auto it = placed.find(t.name);
        if (it == placed.end())
          throw std::runtime_error(path + " holds " + t.name + ", which " +
                                   kIndexName + " does not name");
        if (it->second != shard)
          throw std::runtime_error(std::string(kIndexName) + " places " +
                                   t.name + " in " + it->second +
                                   ", but it is in " + shard);
      }
      TensorEntry e;
      e.file = path;
      e.begin = h.payload_offset + t.begin;
      e.end = h.payload_offset + t.end;
      e.shape = t.shape;
      e.dtype = t.dtype;
      w.tensors_.emplace(t.name, std::move(e));
    }
  }
  for (const auto& kv : placed) {
    if (!w.tensors_.count(kv.first))
      throw std::runtime_error(std::string(kIndexName) + " places " +
                               kv.first + " in " + kv.second +
                               ", which does not hold it");
  }
  return w;
}

const TensorEntry* WeightsIndex::Find(const std::string& name) const {
  const auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

std::vector<std::pair<std::string, std::vector<std::uint64_t>>>
ExpectedTensors(const ModelConfig& c) {
  using U = std::uint64_t;
  const U H = static_cast<U>(c.hidden), I = static_cast<U>(c.inter),
          D = static_cast<U>(c.head_dim),
          QW = static_cast<U>(c.heads) * static_cast<U>(c.head_dim),
          KW = static_cast<U>(c.kv_heads) * static_cast<U>(c.head_dim),
          V = static_cast<U>(c.vocab);
  std::vector<std::pair<std::string, std::vector<U>>> t;
  t.push_back({"model.embed_tokens.weight", {V, H}});
  t.push_back({"model.norm.weight", {H}});
  if (!c.tied)
    t.push_back({"lm_head.weight", {V, H}});
  for (int l = 0; l < c.layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    t.push_back({p + "input_layernorm.weight", {H}});
    t.push_back({p + "post_attention_layernorm.weight", {H}});
    t.push_back({p + "self_attn.q_norm.weight", {D}});
    t.push_back({p + "self_attn.k_norm.weight", {D}});
    t.push_back({p + "self_attn.q_proj.weight", {QW, H}});
    t.push_back({p + "self_attn.k_proj.weight", {KW, H}});
    t.push_back({p + "self_attn.v_proj.weight", {KW, H}});
    t.push_back({p + "self_attn.o_proj.weight", {H, QW}});
    t.push_back({p + "mlp.gate_proj.weight", {I, H}});
    t.push_back({p + "mlp.up_proj.weight", {I, H}});
    t.push_back({p + "mlp.down_proj.weight", {H, I}});
  }
  return t;
}

std::string CheckTensors(const WeightsIndex& index, const ModelConfig& cfg) {
  for (const auto& [name, shape] : ExpectedTensors(cfg)) {
    const TensorEntry* e = index.Find(name);
    if (e == nullptr)
      return "missing tensor " + name;
    if (e->dtype != safetensors::Dtype::kBF16)
      return "tensor " + name + " is " +
             std::string(safetensors::Name(e->dtype)) + ", not BF16";
    if (e->shape != shape)
      return "unexpected shape for " + name + ": " + ShapeText(e->shape) +
             ", expected " + ShapeText(shape);
  }
  return {};
}

const TensorEntry& TensorReader::Entry(const std::string& name) {
  const TensorEntry* e = index_.Find(name);
  if (e == nullptr)
    throw std::runtime_error("missing tensor " + name);
  if (e->dtype != safetensors::Dtype::kBF16)
    throw std::runtime_error("tensor " + name + " is not BF16");
  return *e;
}

std::ifstream& TensorReader::Stream(const std::string& file) {
  auto& s = streams_[file];
  if (!s) {
    s = std::make_unique<std::ifstream>(file, std::ios::binary);
    if (!*s)
      throw std::runtime_error("cannot open " + file);
  }
  return *s;
}

void TensorReader::ReadBf16(const std::string& name,
                            const std::vector<std::uint64_t>& shape,
                            std::vector<char>* out) {
  const TensorEntry& e = Entry(name);
  if (e.shape != shape)
    throw std::runtime_error("unexpected shape for " + name + ": " +
                             ShapeText(e.shape) + ", expected " +
                             ShapeText(shape));
  const std::uint64_t n = e.end - e.begin;
  out->resize(static_cast<std::size_t>(n));
  std::ifstream& f = Stream(e.file);
  f.clear();
  f.seekg(static_cast<std::streamoff>(e.begin));
  f.read(out->data(), static_cast<std::streamsize>(n));
  if (!f)
    throw std::runtime_error("short read for " + name);
}

void TensorReader::ReadRange(const std::string& name, std::uint64_t offset,
                             std::uint64_t bytes, char* out) {
  const TensorEntry& e = Entry(name);
  if (offset > e.end - e.begin || bytes > e.end - e.begin - offset)
    throw std::runtime_error("range outside tensor " + name);
  std::ifstream& f = Stream(e.file);
  f.clear();
  f.seekg(static_cast<std::streamoff>(e.begin + offset));
  f.read(out, static_cast<std::streamsize>(bytes));
  if (!f)
    throw std::runtime_error("short read for " + name);
}

}  // namespace gufo::models::qwen3_reranker_8b
