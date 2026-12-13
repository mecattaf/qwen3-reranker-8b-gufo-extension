# GPU run of the Q8_0 form, 2026-12-13

One GPU kit job, `rr8b-q8-gpu-all-20261213T082214Z` (payload `tools/kit/rr8b-q8-gpu-all.sh`), in a
single lane acquisition: `ops`, `parity-q8`, `serve-q8`, `bench-q8`, `bench-bf16`, each in its own
directory. Host paths are replaced by placeholders: `$KIT` (the GPU kit), `$MODEL_DIR` (the
`Qwen/Qwen3-Reranker-8B` directory at the revision of `models.lock.json`), `$STORE` (the SDK-route
install) and `<module>` (the module file's hash name).

- Device: Ryzen AI Max, gfx1151, Linux 7.4.0-rc6. Host: Gufo v0.41.0 (06aea4c), extension API 0.3.76.
- Sources: `staged-head.txt` (e90c619). The release constants were changed after the run
  (`kQ8Default = false`); every step passed the weights option explicitly, so no figure depends on them.
- Time on the device: 08:22:37Z to 08:29:58Z, 7 min 21 s (`phases.txt`).
- No `overlap` marker: no CPU-lane job shared the machine, so the speed figures are clean.
- The job's exit code is 1 because `engine_test` exits non-zero when G1 fails (`summary.txt`:
  `parity-q8=1`); G1r passed, so the payload went on with the later steps, and reran parity once with
  `--safe` (one pair per forward).
- `kernel.txt` holds the kit's own line. A direct `journalctl -k` over the job window shows no amdgpu
  reset, ring timeout or page fault (only `PME: Spurious native interrupt` lines of a PCIe port).

| File | Content |
|---|---|
| `job.log`, `status.json`, `mem.tsv`, `phases.txt`, `summary.txt` | Kit admission, exit code, 1 Hz samples (epoch, GTT bytes, VRAM bytes, MemAvailable KiB), step times, step exit codes. |
| `ops/q8_ops.log` | `qwen3_reranker_8b_q8_ops_hip_test`: 51 checks of the Q8_0 kernels. |
| `parity-q8/engine-q8.log`, `report-q8.json`, `dump-q8.json` | `qwen3_reranker_8b_engine_test --set r8b --weights q8_0`: G1, G1r, G2q, cancellation, load split, device bytes, per-pair margins. |
| `parity-q8/*-safe.*` | The same with `--safe` (one pair per forward). |
| `parity-q8/compare-q8.txt`, `compare-q8-vs-q8round.txt` | `tests/oracle/compare_ref.py` against `ref_fp32.json` and against the Q8-rounded reference (`tests/goldens/r8b-q8round/`). |
| `serve-q8/*` | `gufo serve rerank --qwen3-reranker-8b-weights q8_0` with the SDK-route module: diagnose, `/v1/models`, G4 on `/v1/rerank` and `/v2/rerank` (`serve-parity.json`), server log, RSS. |
| `bench-q8/*`, `bench-bf16/*` | `qwen3_reranker_8b_bench` with `--weights q8_0` and `--weights bf16`: 8 pairs of about 300 tokens, the 40-document query t00 (BF16 also with the shared prefix); `*.peak.txt` peak GTT and VmHWM, `*.mem.tsv` 1 Hz samples. |
| `*/gpu.txt` | GTT and VRAM counters before and after each step. |
