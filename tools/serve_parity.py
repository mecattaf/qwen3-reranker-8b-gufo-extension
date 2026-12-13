#!/usr/bin/env python3
"""G4 over HTTP: score the frozen r8b pairs through a running rerank server
(`POST /v1/rerank` and/or `/v2/rerank`) and compare with the FP32 reference.

One request per query set: the query, the set's documents in file order, the
pair's instruction. For each pair the served `relevance_score` must be within
--tol (default 0.03) of sigmoid(reference margin), and the served order must
agree with the reference order for every two documents whose reference
probabilities differ by more than --tol (closer ones may swap).

    python3 -I tools/serve_parity.py --url http://127.0.0.1:8080 \
        --pairs tests/goldens/r8b/pairs.json --ref $OUT/ref_fp32.json \
        --model qwen3-reranker-8b --out parity.json [--routes v1,v2] [--tol 0.03]
        [--sets q00 --max-docs 8]

Pairs without a reference entry (a partial capture) are skipped and counted.
Standard library only.
"""
import argparse
import json
import math
import sys
import urllib.error
import urllib.request

ROUTES = {"v1": "/v1/rerank", "v2": "/v2/rerank"}


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def rerank(url, route, body):
    req = urllib.request.Request(
        url.rstrip("/") + route, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", "replace")
        try:
            return err.code, json.loads(raw)
        except ValueError:
            return err.code, {"raw": raw[:500]}


def groups(pairs, ref, sets=None, max_docs=None):
    by, skipped = {}, 0
    for p in pairs:
        if sets and p["set"] not in sets:
            continue
        if p["id"] in ref:
            by.setdefault(p["set"], []).append(p)
        else:
            skipped += 1
    if max_docs:
        by = {k: v[:max_docs] for k, v in by.items()}
    return by, skipped


def check_route(args, route, by, ref):
    rows, order_bad, status_bad = [], [], []
    for sid, ps in by.items():
        body = {"model": args.model, "query": ps[0]["query"],
                "documents": [p["document"] for p in ps]}
        if ps[0].get("instruction"):
            body["instruction"] = ps[0]["instruction"]
        status, out = rerank(args.url, route, body)
        if status != 200:
            status_bad.append({"set": sid, "status": status, "body": out})
            print(f"{route} {sid}: HTTP {status} {json.dumps(out)[:200]}", flush=True)
            continue
        results = out["results"]
        assert len(results) == len(ps), (len(results), len(ps))
        served = [r["relevance_score"] for r in sorted(results, key=lambda r: r["index"])]
        for p, s in zip(ps, served):
            want = sigmoid(ref[p["id"]]["margin"])
            rows.append({"id": p["id"], "set": sid, "served": s, "ref_prob": want,
                         "abs_diff": abs(s - want)})
        # served order (results come sorted) against the reference order
        rank = {r["index"]: k for k, r in enumerate(results)}
        probs = [sigmoid(ref[p["id"]]["margin"]) for p in ps]
        for i in range(len(ps)):
            for j in range(len(ps)):
                if probs[i] - probs[j] > args.tol and rank[i] > rank[j]:
                    order_bad.append([ps[i]["id"], ps[j]["id"]])
        print(f"{route} {sid}: {len(ps)} docs, usage {out.get('usage')}", flush=True)
    diffs = [r["abs_diff"] for r in rows]
    worst = max(rows, key=lambda r: r["abs_diff"]) if rows else None
    res = {"route": route, "pairs": len(rows), "max_abs_diff": max(diffs, default=None),
           "mean_abs_diff": sum(diffs) / len(diffs) if diffs else None,
           "worst": worst["id"] if worst else None,
           "score_violations": [r["id"] for r in rows if r["abs_diff"] > args.tol],
           "order_violations": order_bad, "http_errors": status_bad, "rows": rows}
    res["pass"] = bool(rows) and not status_bad and not res["score_violations"] and not order_bad
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="qwen3-reranker-8b")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=0.03)
    ap.add_argument("--routes", default="v1,v2")
    ap.add_argument("--sets", default="", help="comma list of query sets (default all)")
    ap.add_argument("--max-docs", type=int, default=0, help="first N documents per set")
    args = ap.parse_args()
    pairs = json.load(open(args.pairs, encoding="utf-8"))
    ref = json.load(open(args.ref))
    by, skipped = groups(pairs, ref, set(filter(None, args.sets.split(","))),
                         args.max_docs)
    results = [check_route(args, ROUTES[r], by, ref) for r in args.routes.split(",")]
    out = {"tol": args.tol, "skipped_no_reference": skipped, "routes": results,
           "pass": all(r["pass"] for r in results)}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    for r in results:
        print(f"{r['route']}: {'pass' if r['pass'] else 'FAIL'}, {r['pairs']} pairs, "
              f"max |dP| {r['max_abs_diff']}, mean {r['mean_abs_diff']}, "
              f"{len(r['order_violations'])} order violations")
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
