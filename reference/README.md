# Reference for Qwen3-Reranker-8B

`run_official.py` builds the frozen reference for the `r8b` set (81 pairs cut
from Gufo's MIT goldens, `tests/goldens/r8b/pairs.json`): the prompt token ids
(`hf_ids.json`) and the FP32 transformers margins (`ref_fp32.json`). The
margin is `l_yes - l_no`, the logits of the tokens "yes" (9693) and "no"
(2152) after the prompt, read from `1_LogitScore/config.json`.

Needs Python with torch (CPU) and transformers 5.x. The checkpoint is
`Qwen/Qwen3-Reranker-8B` at revision `77d193c791ed757ca307ee72715aa132723da912`
in `$MODEL_DIR`. FP32 weights take about 33 GB of RAM.

```sh
# 1. Token ids only (no weights loaded, a few GB of RAM)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -I reference/run_official.py \
  --model-dir $MODEL_DIR --pairs tests/goldens/r8b/pairs.json \
  --out-dir $OUT --ids-only

# 2. FP32 reference (resumable; stops cleanly after the budget)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=16 \
  python3 -I reference/run_official.py \
  --model-dir $MODEL_DIR --pairs tests/goldens/r8b/pairs.json \
  --out-dir $OUT --threads 16 --budget-seconds 2400
```

`tools/kit/rr8b-fp32-ref.sh` wraps step 2 as one job for a host with a job
runner. Outputs: `hf_ids.json`, `ref_fp32.json`, `PROVENANCE.json` (revision,
file hashes, library versions, threads, seconds, pairs done, tokens).

Compare an engine dump with the reference:

```sh
python3 tests/oracle/compare_ref.py $DUMP $OUT/ref_fp32.json \
  tests/goldens/r8b/pairs.json [--tol 0.15]
```

Pairs and the prompt come from Gufo (MIT, Copyright (c) 2026 gufo
contributors).

The pair documents are verbatim sections of Gufo's public documentation. They
mention the hardware family and example paths such as `/home/gufo/...`; those
are the sources' own text, kept verbatim, and no host of this project.
