# GPU run, 2026-12-13

One GPU kit job, `rr8b-gpu-all-20261213T025332Z` (payload `tools/kit/rr8b-gpu-all.sh`), which runs
`rr8b-gpu-parity.sh`, `rr8b-gpu-serve.sh` and `rr8b-gpu-bench.sh` one after another in a single lane
acquisition. Host paths are replaced by placeholders: `$KIT` (the GPU kit), `$WORK` (the work
directory), `$EXT` (the staged checkout), `$MODEL_DIR` (the `Qwen/Qwen3-Reranker-8B` directory at the
revision of `models.lock.json`), `$MODULE_ROOT` and `$STORE` (the SDK-route install), and `<module>`
(the module file's hash name).

- Device: Ryzen AI Max, gfx1151, Linux 7.4.0-rc6. Host: Gufo v0.41.0 (06aea4c), extension API 0.3.76.
- Sources: `staged-head.txt` (1ea33ef). The commits after it change only docs and kit payloads.
- Time on the device: 03:30:34Z to 03:38:39Z, 8 min 5 s for all three steps (`phases.txt`).
- `overlap` exists: the CPU lane ran other jobs at the same time. Accuracy results are unaffected;
  the speed figures were measured under that CPU load.
- `kernel.txt` holds the kit's own line. A direct `journalctl -k` over the job window returned
  "-- No entries --": no amdgpu reset, ring timeout or page fault.

| File | Content |
|---|---|
| `job.log`, `status.json`, `mem.tsv` | Kit admission, exit code, 1 Hz samples (epoch, GTT bytes, VRAM bytes, MemAvailable KiB). |
| `parity/engine-default.log`, `parity/report-default.json` | `qwen3_reranker_8b_engine_test --set r8b`, default options: G1, G1r, G2, load seconds, device bytes, per-pair margins. |
| `parity/dump-default.json`, `parity/compare-default.txt` | The same margins checked by `tests/oracle/compare_ref.py` against `ref_fp32.json`. |
| `serve/*` | `gufo serve rerank` with the SDK-route module: diagnose, `/v1/models`, G4 on `/v1/rerank` and `/v2/rerank` (`serve-parity.json`), server log, RSS. |
| `bench/*` | `qwen3_reranker_8b_bench`: 8 pairs of about 300 tokens, and the 40-document query t00. |
| `*/gpu.txt` | GTT and VRAM counters before and after each step. |
