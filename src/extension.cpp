// Host-side registration (no GPU code): a provider without a factory, so
// diagnostics and probes work on machines without a GPU. The GPU provider
// (provider.cpp) registers the factory.
#include <gufo/ext/registry.hpp>
#include <gufo/ext/rerank.hpp>

#include "src/probe.hpp"

void qwen3_reranker_8b_register(gufo::ext::Registry& registry) {
#if !defined(ENGINE_ENABLE_HIP)
  registry.AddRerankProvider({
      .id = "qwen3-reranker-8b",
      .probe =
          [](std::string_view root) {
            return gufo::models::qwen3_reranker_8b::ProbeQwen3Reranker(root);
          },
      .resolve =
          [](std::string_view root, std::string* error) {
            return gufo::models::qwen3_reranker_8b::ResolveQwen3Reranker(root,
                                                                      error);
          },
      .create_with_options = nullptr,
  });
#else
  (void)registry;
#endif
}
