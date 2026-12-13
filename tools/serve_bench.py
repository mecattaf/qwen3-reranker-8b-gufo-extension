#!/usr/bin/env python3
"""Latency and throughput of a running rerank server, plus request checks.

Requests (client wall time on the serving host; tokens come from the response's
`usage.prompt_tokens`):
  short_1      one document, the first pair of the set
  query_40     the 40 documents of the last query set (one request)
  long_1       the single long pair (the set with one document)
Checks (gated): a document far over 8,192 tokens returns 400
`context_length_exceeded` without `truncate` and 200 with it; an empty query
returns 400.

    python3 -I tools/serve_bench.py --url http://127.0.0.1:8080 \
        --pairs tests/goldens/r8b/pairs.json --model qwen3-reranker-8b \
        --out serve-bench.json [--route /v1/rerank] [--repeats 3]

Standard library only.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request


def post(url, route, body):
    req = urllib.request.Request(
        url.rstrip("/") + route, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            status, raw = resp.status, resp.read()
    except urllib.error.HTTPError as err:
        status, raw = err.code, err.read()
    seconds = time.perf_counter() - start
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except ValueError:
        parsed = {"raw": raw.decode("utf-8", "replace")[:500]}
    return status, parsed, seconds


def error_code(parsed):
    err = parsed.get("error") if isinstance(parsed, dict) else None
    return err.get("code") if isinstance(err, dict) else None


def timed(args, body, repeats):
    status, parsed, _ = post(args.url, args.route, body)  # warm-up
    if status != 200:
        raise SystemExit(f"warm-up returned {status}: {parsed}")
    runs, tokens = [], None
    for _ in range(repeats):
        status, parsed, seconds = post(args.url, args.route, body)
        if status != 200:
            raise SystemExit(f"request returned {status}: {parsed}")
        runs.append(seconds)
        tokens = parsed.get("usage", {}).get("prompt_tokens")
    med = statistics.median(runs)
    row = {"repeats": repeats, "seconds": [round(s, 4) for s in runs],
           "median_s": round(med, 4), "min_s": round(min(runs), 4),
           "documents": len(body["documents"]), "prompt_tokens": tokens}
    if tokens:
        row["tokens_per_s"] = round(tokens / med, 1)
    return row


def request(args, ps, **extra):
    body = {"model": args.model, "query": ps[0]["query"],
            "documents": [p["document"] for p in ps]}
    if ps[0].get("instruction"):
        body["instruction"] = ps[0]["instruction"]
    body.update(extra)
    return body


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="qwen3-reranker-8b")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--route", default="/v1/rerank", choices=["/v1/rerank", "/v2/rerank"])
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    pairs = json.load(open(args.pairs, encoding="utf-8"))
    by = {}
    for p in pairs:
        by.setdefault(p["set"], []).append(p)
    singles = [v for v in by.values() if len(v) == 1]
    big = [v for v in by.values() if len(v) >= 40]

    checks = {}
    ps = pairs[:1]
    over = "The quick brown fox jumps over the lazy dog. " * 3000   # about 30k tokens
    status, parsed, _ = post(args.url, args.route, request(args, ps[:1]) | {"documents": [over]})
    checks["over_limit_without_truncate"] = {
        "status": status, "code": error_code(parsed),
        "pass": status == 400 and error_code(parsed) == "context_length_exceeded"}
    status, parsed, _ = post(args.url, args.route,
                             request(args, ps[:1]) | {"documents": [over], "truncate": True})
    checks["over_limit_with_truncate"] = {
        "status": status, "tokens": parsed.get("usage", {}).get("prompt_tokens"),
        "pass": status == 200}
    status, parsed, _ = post(args.url, args.route, request(args, ps[:1]) | {"query": ""})
    checks["empty_query"] = {"status": status, "code": error_code(parsed),
                             "pass": status == 400}
    for name, c in checks.items():
        print(f"{name}: {json.dumps(c)}", flush=True)

    perf = {"short_1": timed(args, request(args, pairs[:1]), args.repeats * 3)}
    if big:
        perf["query_40"] = timed(args, request(args, big[-1][:40]), args.repeats)
    if singles:
        perf["long_1"] = timed(args, request(args, singles[0]), args.repeats)
    for name, row in perf.items():
        print(f"{name}: {json.dumps(row)}", flush=True)
    result = {"route": args.route, "checks": checks,
              "pass": all(c["pass"] for c in checks.values()), "perf": perf,
              "measured_by": "client wall time on the serving host"}
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"request checks {'pass' if result['pass'] else 'FAIL'}", flush=True)
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
