# Qwen3-Reranker-8B model extension (out-of-tree).
#
# Host tier: configuration, probe, prompt template, tokenization and the
# weights index (model.safetensors.index.json and the shard headers). No HIP,
# so diagnostics, probes and the CPU tests work on machines without a GPU.
# External extensions include only their own directory and Gufo's public
# <gufo/ext/...> headers and link gufo_ext_runtime (plus gufo::qwen_family for
# the shared Qwen tokenizer and gufo_ext_hip for the HIP headers).
gufo_extension_target(
  NAME gufo_qwen3_reranker_8b
  SOURCES
    src/config.cpp
    src/probe.cpp
    src/prompt.cpp
    src/weights_index.cpp
    src/extension.cpp
    src/q8/q8_quantize.cpp
    src/q8/engine_q8_weights.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo::qwen_family
)

# The engines (BF16, and Q8_0 in src/q8/engine_q8.cpp), runner and provider
# registration (HIP only).
gufo_extension_target(
  NAME gufo_qwen3_reranker_8b_hip
  SOURCES
    src/engine.cpp
    src/q8/engine_q8.cpp
    src/runner.cpp
    src/provider.cpp
  LINK_LIBRARIES
    gufo_qwen3_reranker_8b
    gufo_ext_runtime
    gufo::qwen_family
    gufo_ext_hip
    hip::host
)
if(TARGET gufo_qwen3_reranker_8b_hip)
  gufo_extension_hip_sources(gufo_qwen3_reranker_8b_hip SOURCES src/hip/kernels.hip src/q8/ops.hip)
endif()

foreach(target IN ITEMS gufo_qwen3_reranker_8b gufo_qwen3_reranker_8b_hip)
  if(TARGET ${target})
    target_include_directories(${target} PUBLIC
      "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
  endif()
endforeach()

set(_qwen3_reranker_8b_goldens "${GUFO_EXTENSION_BUILD_ROOT}/tests/goldens")
set(_qwen3_reranker_8b_fixtures "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")

# CPU tests: no GPU, no model needed. Labelled `cpu` so the CPU lane
# (-L cpu -LE 'gpu|hip|npu') runs them; model-dependent checks exit 77 (skipped)
# unless QWEN3_RERANKER_8B_MODEL names a model directory.
function(_qwen3_reranker_8b_cpu_test name source label)
  gufo_extension_target(
    NAME ${name}
    SOURCES ${source}
    LINK_LIBRARIES gufo_qwen3_reranker_8b gufo_ext_runtime gufo_ext_core
  )
  if(TARGET ${name})
    target_compile_definitions(${name} PRIVATE
      "QWEN3_RERANKER_8B_GOLDENS_DIR=\"${_qwen3_reranker_8b_goldens}\"")
    add_test(NAME qwen3_reranker_8b.${label} COMMAND ${name})
    set_tests_properties(qwen3_reranker_8b.${label} PROPERTIES
      LABELS "qwen3_reranker_8b;cpu"
      SKIP_RETURN_CODE 77)
  endif()
endfunction()

_qwen3_reranker_8b_cpu_test(qwen3_reranker_8b_probe_test tests/probe_test.cpp probe)
_qwen3_reranker_8b_cpu_test(qwen3_reranker_8b_config_test tests/config_test.cpp config)
_qwen3_reranker_8b_cpu_test(qwen3_reranker_8b_prompt_test tests/prompt_test.cpp prompt)
# The engine's host-side plan: head split, two-pass attention equivalence,
# weights index, device-memory table; with QWEN3_RERANKER_8B_MODEL the real
# shard headers (no tensor data).
_qwen3_reranker_8b_cpu_test(qwen3_reranker_8b_plan_test tests/plan_test.cpp plan)

# Shared Q8_0 at-load quantizer (src/q8, see src/q8/README.md): CPU test against
# a fixture in the ggml layout.
gufo_extension_target(
  NAME qwen3_reranker_8b_q8_quantize_test
  SOURCES tests/q8_quantize_test.cpp
  LINK_LIBRARIES gufo_qwen3_reranker_8b gufo_ext_runtime gufo_ext_core
)
if(TARGET qwen3_reranker_8b_q8_quantize_test)
  target_compile_definitions(qwen3_reranker_8b_q8_quantize_test PRIVATE
    "GUFOEXT_Q8_FIXTURE_DIR=\"${_qwen3_reranker_8b_fixtures}\"")
  add_test(NAME qwen3_reranker_8b.q8_quantize COMMAND qwen3_reranker_8b_q8_quantize_test)
  set_tests_properties(qwen3_reranker_8b.q8_quantize PROPERTIES
    LABELS "qwen3_reranker_8b;cpu"
    SKIP_RETURN_CODE 77)
endif()

# The Q8_0 engine's host side (src/q8/engine_q8_weights.hpp) on synthetic
# checkpoints: the quantized linears, the BF16 embedding, the exact norms, the
# refusals and the batch packing. No GPU, no model.
_qwen3_reranker_8b_cpu_test(qwen3_reranker_8b_q8_weights_test tests/q8_weights_test.cpp q8_weights)

# Test oracle, never shipped: an fp32 CPU forward of the real checkpoint in the
# engine's layout (shards, head split, untied head) on two r8b pairs against
# the FP32 reference. Needs QWEN3_RERANKER_8B_MODEL and tests/goldens/r8b
# (skipped otherwise); minutes of CPU, so not a PR check.
gufo_extension_target(
  NAME qwen3_reranker_8b_cpuref_test
  SOURCES
    tests/cpuref_test.cpp
    tests/support/cpu_forward.cpp
  LINK_LIBRARIES gufo_qwen3_reranker_8b gufo_ext_runtime gufo_ext_core
)
if(TARGET qwen3_reranker_8b_cpuref_test)
  target_compile_definitions(qwen3_reranker_8b_cpuref_test PRIVATE
    "QWEN3_RERANKER_8B_GOLDENS_DIR=\"${_qwen3_reranker_8b_goldens}\"")
  add_test(NAME qwen3_reranker_8b.cpuref COMMAND qwen3_reranker_8b_cpuref_test)
  set_tests_properties(qwen3_reranker_8b.cpuref PROPERTIES
    LABELS "qwen3_reranker_8b;cpu;quality;external-model"
    RESOURCE_LOCK qwen3_reranker_8b_model
    SKIP_RETURN_CODE 77)
endif()

# GPU test of the accuracy and exactness guarantees (needs the model in
# QWEN3_RERANKER_8B_MODEL) and the margin dumper behind the timings. GPU lane
# only; not run by the CPU lane.
function(_qwen3_reranker_8b_hip_target name source)
  gufo_extension_target(
    NAME ${name}
    SOURCES ${source}
    LINK_LIBRARIES gufo_qwen3_reranker_8b_hip gufo_qwen3_reranker_8b
                   gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host
  )
  if(TARGET ${name})
    target_compile_definitions(${name} PRIVATE
      "QWEN3_RERANKER_8B_GOLDENS_DIR=\"${_qwen3_reranker_8b_goldens}\"")
  endif()
endfunction()

_qwen3_reranker_8b_hip_target(qwen3_reranker_8b_engine_test tests/engine_test.cpp)
_qwen3_reranker_8b_hip_target(qwen3_reranker_8b_bench tests/bench/bench.cpp)

if(TARGET qwen3_reranker_8b_engine_test)
  add_test(NAME qwen3_reranker_8b.engine COMMAND qwen3_reranker_8b_engine_test)
  set_tests_properties(qwen3_reranker_8b.engine PROPERTIES
    LABELS "qwen3_reranker_8b;gpu;hip;gfx1151;quality;external-model"
    RESOURCE_LOCK qwen3_reranker_8b_model
    SKIP_RETURN_CODE 77)
endif()

# Device test of the shared Q8_0 kernels (src/q8/ops.hip) and the quantizer
# that feeds them. GPU lane only; no model needed.
gufo_extension_target(
  NAME qwen3_reranker_8b_q8_ops_hip_test
  SOURCES tests/q8_ops_hip_test.cpp
  LINK_LIBRARIES gufo_qwen3_reranker_8b_hip gufo_qwen3_reranker_8b
                 gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host
)
if(TARGET qwen3_reranker_8b_q8_ops_hip_test)
  add_test(NAME qwen3_reranker_8b.q8_ops COMMAND qwen3_reranker_8b_q8_ops_hip_test)
  set_tests_properties(qwen3_reranker_8b.q8_ops PROPERTIES
    LABELS "qwen3_reranker_8b;gpu;hip;gfx1151"
    SKIP_RETURN_CODE 77)
endif()

# Test only: the same engine and kernels compiled at the 0.6B shape
# (QRR8B_SHAPE_06B, src/hip/shape.hpp) and run with Gufo's in-tree engine test
# against the in-tree goldens (tests/goldens/intree) and Qwen3-Reranker-0.6B
# from QWEN3_RERANKER_06B_MODEL. It tells an import or shape-header mistake
# from an 8B one. It links the host library only (its own engine and kernels).
gufo_extension_target(
  NAME qwen3_reranker_8b_engine06b_test
  SOURCES
    src/engine.cpp
    tests/engine06b_test.cpp
  LINK_LIBRARIES
    gufo_qwen3_reranker_8b
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_hip
    hip::host
)
if(TARGET qwen3_reranker_8b_engine06b_test)
  gufo_extension_hip_sources(qwen3_reranker_8b_engine06b_test
    SOURCES src/hip/kernels.hip)
  # Target-wide (CXX and HIP sources of this target only; the shipped targets
  # never see it).
  target_compile_definitions(qwen3_reranker_8b_engine06b_test PRIVATE
    QRR8B_SHAPE_06B
    "QWEN3_RERANKER_8B_GOLDENS_DIR=\"${_qwen3_reranker_8b_goldens}\"")
  add_test(NAME qwen3_reranker_8b.engine06b
    COMMAND qwen3_reranker_8b_engine06b_test --full)
  set_tests_properties(qwen3_reranker_8b.engine06b PROPERTIES
    LABELS "qwen3_reranker_8b;gpu;hip;gfx1151;quality;external-model"
    RESOURCE_LOCK qwen3_reranker_8b_model
    SKIP_RETURN_CODE 77)
endif()

# Source extensions own installation of their additional data and notices.
install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/THIRD_PARTY_NOTICES.md"
  DESTINATION share/licenses/gufo/extensions/qwen3_reranker_8b)
