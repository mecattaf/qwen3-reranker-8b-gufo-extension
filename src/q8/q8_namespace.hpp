// SPDX-License-Identifier: MIT
// The one line that differs between the extensions carrying this directory:
// every file in src/q8 and its tests name their namespace only through it, so
// two modules loaded into one process never share a symbol.
#pragma once
#define GUFOEXT_Q8_NS qwen3_reranker_8b_q8
