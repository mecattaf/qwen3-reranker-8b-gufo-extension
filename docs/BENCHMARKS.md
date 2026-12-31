# Qwen3-Reranker-8B benchmarks

Extension `qwen3_reranker_8b` 0.2.3, measured on Gufo v0.46.0 (`bfb658d4`) built with the extension as a module
(Nix `withExtensionModules`). Host: AMD Strix Halo (`gfx1151`, 125 GiB unified memory, 32 threads), Linux 7.4.0, power profile `balanced`. Date: 2026-12-31.
Model: `Qwen/Qwen3-Reranker-8B`, official BF16 safetensors, default weights of the extension (served as `qwen3-reranker-8b`). The 40-document request is 42,780 prompt tokens.

All numbers are Gufo only, over HTTP, from gufo's `tools/bench/model-bench.py`. One model server ran at a time
on an otherwise idle GPU, and no model download was running. The numbers in this file come from
`benchmarks.json` beside it.

## Served request

One query ("how do I enable prefix caching and what does it cost in memory") against N documents, each a
600-word section of Gufo's own `docs/*.md` at commit `194db882` (the corpus of gufo's reranker cards). `gufo serve rerank`,
one warm-up request, then three timed requests per row, median. Time is the HTTP round trip of the whole request; at
concurrency 4 four identical requests are sent at once and the median over every request is shown.

<!-- bench:requests -->
| Documents per request | Concurrent requests | Total (s) | Input throughput (tok/s) |
| ---: | ---: | ---: | ---: |
| 8 | 1 | 3.581 | 2,466 |
| 8 | 4 | 8.945 | 2,468 |
| 40 | 1 | 17.109 | 2,500 |
<!-- /bench -->

Input throughput is prompt tokens of one request times the concurrency over the round wall time.

## Loading and memory

Loading is the time from process start to the first HTTP 200 on `/ready`, with the model files dropped from the page cache before each launch (`echo 3 > /proc/sys/vm/drop_caches`). Runtime libraries are not dropped; the figure is one launch.

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| BF16 | 4.55 |
<!-- /bench -->

Memory is the peak device-global HIP memory in use (`hipMemGetInfo` total minus free, sampled every 100 ms) during the 40-document workload, minus what was in use before the server started.

<!-- bench:memory -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| 40 documents | 15.73 |
<!-- /bench -->

## Not measured

- The Q8_0 option (`--qwen3-reranker-8b-weights q8_0`, served as `qwen3-reranker-8b-q8`) was not measured here.
- No reference (llama.cpp) was run; the cards carry no comparison column.
- Documents per request above 40 and concurrency above 4 were not measured; each row is one warm-up and three timed requests, not repeated sweeps.
