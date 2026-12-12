# Qwen3-Reranker-8B model extension (out-of-tree).
#
# Host tier: configuration, probe, prompt template and tokenization. No HIP, so
# diagnostics, probes and the CPU tests work on machines without a GPU.
# External extensions include only their own directory and Gufo's public
# <gufo/ext/...> headers and link gufo_ext_runtime (plus gufo::qwen_family for
# the shared Qwen tokenizer and gufo_ext_hip for the HIP headers).
gufo_extension_target(
  NAME gufo_qwen3_reranker_8b
  SOURCES
    src/config.cpp
    src/probe.cpp
    src/prompt.cpp
    src/extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo::qwen_family
)

# The engine, runner and provider registration (HIP only).
gufo_extension_target(
  NAME gufo_qwen3_reranker_8b_hip
  SOURCES
    src/engine.cpp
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
  gufo_extension_hip_sources(gufo_qwen3_reranker_8b_hip SOURCES src/hip/kernels.hip)
endif()

foreach(target IN ITEMS gufo_qwen3_reranker_8b gufo_qwen3_reranker_8b_hip)
  if(TARGET ${target})
    target_include_directories(${target} PUBLIC
      "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
  endif()
endforeach()

set(_qwen3_reranker_8b_goldens "${GUFO_EXTENSION_BUILD_ROOT}/tests/goldens")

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
  add_test(NAME qwen3_reranker_8b.engine COMMAND qwen3_reranker_8b_engine_test --full)
  set_tests_properties(qwen3_reranker_8b.engine PROPERTIES
    LABELS "qwen3_reranker_8b;gpu;hip;gfx1151;quality;external-model"
    RESOURCE_LOCK qwen3_reranker_8b_model
    SKIP_RETURN_CODE 77)
endif()

# Source extensions own installation of their additional data and notices.
install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/THIRD_PARTY_NOTICES.md"
  DESTINATION share/licenses/gufo/extensions/qwen3_reranker_8b)
