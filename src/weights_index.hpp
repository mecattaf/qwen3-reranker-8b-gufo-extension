// weights_index.hpp: the tensors of a safetensors checkpoint, single file or
// sharded (host only; no GPU code).
//
// A sharded checkpoint is model.safetensors.index.json (weight_map: tensor
// name -> shard file) plus the shards it names; each shard header is read and
// checked once by Gufo's safetensors reader. Without an index the directory
// must hold model.safetensors (the in-tree layout; the 0.6B regression build
// reads it). The table gives every tensor's file, absolute byte range, shape
// and type; TensorReader reads bytes through it.
#pragma once

#include <cstdint>
#include <fstream>
#include <gufo/ext/safetensors.hpp>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/config.hpp"

namespace gufo::models::qwen3_reranker_8b {

struct TensorEntry {
  std::string file;           // full path of the file holding it
  std::uint64_t begin{0};     // absolute byte offset in that file
  std::uint64_t end{0};       // one past the last byte
  std::vector<std::uint64_t> shape;
  safetensors::Dtype dtype{safetensors::Dtype::kU8};
};

class WeightsIndex {
public:
  // Reads the index (when present) and every shard header. Throws
  // std::runtime_error naming the file and the problem: unreadable index, a
  // shard name that is not a plain file name, a missing shard, a malformed
  // header, a tensor the index places in a shard that does not hold it, or a
  // tensor held by two shards.
  static WeightsIndex Open(const std::string& dir);

  [[nodiscard]] const TensorEntry* Find(const std::string& name) const;
  [[nodiscard]] const std::map<std::string, TensorEntry>& tensors() const {
    return tensors_;
  }
  // The files read, in the order opened (index order of first mention).
  [[nodiscard]] const std::vector<std::string>& files() const {
    return files_;
  }
  [[nodiscard]] bool sharded() const { return sharded_; }

private:
  std::map<std::string, TensorEntry> tensors_;
  std::vector<std::string> files_;
  bool sharded_{false};
};

// The tensors a Qwen3 reranker checkpoint of this shape holds, with their
// shapes: per layer the two norms, q/k norms, q/k/v/o and gate/up/down, then
// the embedding, the final norm and (untied only) lm_head.weight.
std::vector<std::pair<std::string, std::vector<std::uint64_t>>>
ExpectedTensors(const ModelConfig& cfg);

// Checks the table against ExpectedTensors: every expected tensor present,
// BF16 and of its shape. Returns the first problem, empty when none. Extra
// tensors are allowed.
std::string CheckTensors(const WeightsIndex& index, const ModelConfig& cfg);

// Reads tensor bytes, keeping each file open once.
class TensorReader {
public:
  explicit TensorReader(const WeightsIndex& index) : index_(index) {}

  // The whole tensor into *out after checking its type (BF16) and shape.
  void ReadBf16(const std::string& name,
                const std::vector<std::uint64_t>& shape,
                std::vector<char>* out);
  // `bytes` bytes at `offset` bytes into the tensor (BF16 checked; the range
  // must lie inside it).
  void ReadRange(const std::string& name, std::uint64_t offset,
                 std::uint64_t bytes, char* out);

private:
  const TensorEntry& Entry(const std::string& name);
  std::ifstream& Stream(const std::string& file);
  const WeightsIndex& index_;
  std::map<std::string, std::unique_ptr<std::ifstream>> streams_;
};

}  // namespace gufo::models::qwen3_reranker_8b
