#!/usr/bin/env python3
"""Qwen3-Reranker-8B reference: official recipe, FP32 transformers on the CPU.

Adapted from Gufo's reference/run_official.py for Qwen3-Reranker-0.6B
(gufo-org/gufo, MIT, Copyright (c) 2026 gufo contributors). The prompt strings
are the model card's transformers snippet. As in the original, the query,
instruction and document are text: a control-token string in them (<|im_end|>,
<think>, ...) is tokenized as text, never as the token the template writes. The
body is encoded with the model's tokenizer.json stripped of its added tokens.

  run_official.py --model-dir DIR --pairs pairs.json --out-dir OUT --ids-only
      Tokenize only (no weights): writes OUT/hf_ids.json.

  run_official.py --model-dir DIR --pairs pairs.json --out-dir OUT
                  [--budget-seconds N] [--threads 16]
      Also runs the model in FP32, one pair per forward (no padding, no
      cache), and writes OUT/ref_fp32.json {id: {margin, l_yes, l_no,
      n_tokens, truncated}} and OUT/PROVENANCE.json. Resumable: pairs already
      in OUT/ref_fp32.json are skipped. After the budget the script stops
      cleanly after the current pair and writes what it has.

margin = l_yes - l_no, the logits of the tokens "yes" and "no" (ids read from
DIR/1_LogitScore/config.json) after the last prompt token.

  --q8-linears (diagnostic, not a gate)
      Before the FP32 run, round q_proj, k_proj, v_proj, o_proj, gate_proj,
      up_proj and down_proj of every layer through GGUF Q8_0
      (tools/reference/q8_round.py: blocks of 32 along the input axis, binary16
      scale) and keep the dequantized values in FP32. Everything else (the
      embedding table, norms, lm_head) stays as the checkpoint has it. The
      results go to OUT/ref_q8round.json and OUT/PROVENANCE_q8round.json, so
      the FP32 reference is never overwritten. It separates the cost of the
      Q8_0 rounding from any error of the Q8 engine.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements "
    "based on the Query and the Instruct provided. Note that the answer can "
    'only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
DEFAULT_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
Q8_LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
              "down_proj")
MAX_PAIR_TOKENS = 8192
REVISION = "77d193c791ed757ca307ee72715aa132723da912"
HASHED_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json",
                "vocab.json", "merges.txt", "generation_config.json",
                "chat_template.jinja", "model.safetensors.index.json",
                "1_LogitScore/config.json")


def body(query, instruction, document):
    instruction = instruction or DEFAULT_INSTRUCTION
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"


def text_tokenizer(model_dir):
    """The model's tokenizer with no added tokens: every byte of a request is
    text. The template's control tokens come from the full tokenizer."""
    from tokenizers import Tokenizer

    raw = json.loads((Path(model_dir) / "tokenizer.json").read_text())
    raw["added_tokens"] = []
    return Tokenizer.from_str(json.dumps(raw))


def template_ids(model_dir):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    pre = tok.encode(PREFIX, add_special_tokens=False)
    suf = tok.encode(SUFFIX, add_special_tokens=False)
    assert len(pre) == 39 and len(suf) == 9, (len(pre), len(suf))
    return pre, suf, tok


def build_ids(model_dir, pairs):
    pre, suf, tok = template_ids(model_dir)
    text_tok = text_tokenizer(model_dir)
    maxb = MAX_PAIR_TOKENS - len(pre) - len(suf)
    ids, cut = {}, {}
    for p in pairs:
        b = text_tok.encode(body(p["query"], p["instruction"], p["document"]),
                            add_special_tokens=False).ids
        cut[p["id"]] = len(b) > maxb
        ids[p["id"]] = pre + b[:maxb] + suf
    return ids, cut, tok


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(obj, path, indent=0):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=indent) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def q8_round_linears(model, torch):
    """Round the seven linears of every layer through Q8_0, in place (FP32)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"
                           / "reference"))
    from q8_round import q8_0_blocks

    n = 0
    for layer in model.model.layers:
        for mod in (layer.self_attn.q_proj, layer.self_attn.k_proj,
                    layer.self_attn.v_proj, layer.self_attn.o_proj,
                    layer.mlp.gate_proj, layer.mlp.up_proj,
                    layer.mlp.down_proj):
            w = mod.weight
            _, deq = q8_0_blocks(w.detach().numpy())
            with torch.no_grad():
                w.copy_(torch.from_numpy(deq))
            n += 1
    return n


def provenance(model_dir, threads, seconds, done, total_pairs, tokens, torch,
               transformers, stopped, q8_linears=False):
    return {
        "q8_linears": q8_linears,
        "model": "Qwen/Qwen3-Reranker-8B",
        "revision": REVISION,
        "dtype": "float32",
        "attn": "sdpa",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "threads": threads,
        "seconds": round(seconds, 1),
        "pairs_done": done,
        "pairs_total": total_pairs,
        "tokens_done": tokens,
        "stopped_on_budget": stopped,
        "files_sha256": {n: sha256(Path(model_dir) / n) for n in HASHED_FILES
                         if (Path(model_dir) / n).exists()},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ids-only", action="store_true")
    ap.add_argument("--budget-seconds", type=float, default=0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--q8-linears", action="store_true",
                    help="round the seven linears of every layer through "
                    "Q8_0 before the FP32 run (diagnostic)")
    args = ap.parse_args()

    model_dir = args.model_dir.expanduser()
    pairs = json.loads(args.pairs.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ids, cut, tok = build_ids(model_dir, pairs)
    dump(ids, args.out_dir / "hf_ids.json", indent=None)
    total = sum(len(v) for v in ids.values())
    print(f"ids: {len(ids)} pairs, {total} tokens", flush=True)
    if args.ids_only:
        return 0

    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    cfg = json.loads((model_dir / "1_LogitScore" / "config.json").read_text())
    yes_id, no_id = cfg["true_token_id"], cfg["false_token_id"]
    assert tok.convert_tokens_to_ids(["yes", "no"]) == [yes_id, no_id]
    torch.set_num_threads(args.threads)

    ref_name = "ref_q8round.json" if args.q8_linears else "ref_fp32.json"
    ref_path = args.out_dir / ref_name
    refs = json.loads(ref_path.read_text()) if ref_path.exists() else {}
    todo = [p["id"] for p in pairs if p["id"] not in refs]
    print(f"resume: {len(refs)} done, {len(todo)} to do", flush=True)
    start = time.time()
    prev_seconds = 0.0
    prov_path = args.out_dir / ("PROVENANCE_q8round.json" if args.q8_linears
                                else "PROVENANCE.json")
    if prov_path.exists():
        prev_seconds = json.loads(prov_path.read_text()).get("seconds", 0.0)

    stopped = False
    if todo:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.float32, attn_implementation="sdpa",
            local_files_only=True).eval()
        print(f"model loaded in {time.time() - start:.0f} s", flush=True)
        if args.q8_linears:
            t0 = time.time()
            n_round = q8_round_linears(model, torch)
            print(f"Q8_0 rounding of {n_round} linears in "
                  f"{time.time() - t0:.0f} s", flush=True)
        run_start, run_tokens, n = time.time(), 0, 0
        for pid in todo:
            if args.budget_seconds and time.time() - start >= args.budget_seconds:
                stopped = True
                print("budget reached, stopping", flush=True)
                break
            x = torch.tensor([ids[pid]])
            with torch.inference_mode():
                logits = model(x, use_cache=False).logits[0, -1].float()
            l_yes, l_no = logits[yes_id].item(), logits[no_id].item()
            refs[pid] = dict(margin=l_yes - l_no, l_yes=l_yes, l_no=l_no,
                             n_tokens=len(ids[pid]), truncated=cut[pid])
            run_tokens += len(ids[pid])
            n += 1
            if n % 5 == 0:
                dump(refs, ref_path)
                el = time.time() - run_start
                print(f"{len(refs)}/{len(pairs)} pairs, {run_tokens} tokens, "
                      f"{run_tokens / el:.1f} tokens/s", flush=True)
        el = time.time() - run_start
        if n:
            print(f"this run: {n} pairs, {run_tokens} tokens, {el:.0f} s, "
                  f"{run_tokens / el:.1f} tokens/s", flush=True)
    dump(refs, ref_path)
    done_tokens = sum(r["n_tokens"] for r in refs.values())
    dump(provenance(model_dir, args.threads,
                    prev_seconds + time.time() - start, len(refs), len(pairs),
                    done_tokens, torch, transformers, stopped, args.q8_linears),
         prov_path, indent=1)
    print(f"wrote {len(refs)} pairs", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
