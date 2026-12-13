// Host-only (no GPU) probing of a model directory.
#pragma once

#include <string>
#include <string_view>

namespace gufo::models::qwen3_reranker_8b {

// True when `model_root` is an official Qwen3-Reranker-8B checkpoint: config.json
// names Qwen3ForCausalLM with the supported 8B shape, model.safetensors.index.json
// is present (the checkpoint is sharded), and the directory carries the
// reranker marker (chat_template.jinja holding the reranker instruction text,
// or 1_LogitScore/config.json). A plain Qwen3 language model, a 0.6B or 4B
// reranker and a single-file checkpoint are not claimed. No file name or README
// fallback.
bool ProbeQwen3Reranker(std::string_view model_root);

// Checks the artifacts the runner needs: config.json, tokenizer.json, the shard
// index and every shard it names, and 1_LogitScore/config.json with the yes/no
// token ids 9693 and 2152. Fills *error with the first missing or unsupported
// item.
bool ResolveQwen3Reranker(std::string_view model_root, std::string* error);

}  // namespace gufo::models::qwen3_reranker_8b
