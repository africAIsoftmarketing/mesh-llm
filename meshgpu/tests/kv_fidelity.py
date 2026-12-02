#!/usr/bin/env python3
"""KV-cache fidelity test: compares llama-server answers with MeshLLM0 against a CPU reference.

Cases: parallel requests (-np 2, distinct sequences), prompt-cache reuse (partial seq_rm),
and context shift (small context, long generation).
Usage: kv_fidelity.py REF_URL TEST_URL
"""
import json
import sys
import threading
import urllib.request


def complete(url, prompt, n, cache=True):
    body = json.dumps({"prompt": prompt, "n_predict": n, "temperature": 0, "seed": 1,
                       "cache_prompt": cache, "samplers": ["top_k"], "top_k": 1}).encode()
    req = urllib.request.Request(url + "/completion", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    return d["content"], d.get("timings", {}), d.get("truncated"), d.get("tokens_evaluated")


def parallel(url, prompts, n):
    out = [None] * len(prompts)

    def w(i):
        out[i] = complete(url, prompts[i], n)[0]
    ts = [threading.Thread(target=w, args=(i,)) for i in range(len(prompts))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return out


def main(ref, test):
    ok = True
    p = ["The capital of France is", "List three colours of the rainbow:"]
    a, b = parallel(ref, p, 40), parallel(test, p, 40)
    for i in range(len(p)):
        same = a[i] == b[i]
        ok &= same
        print(f"[parallel seq {i}] identique={same}\n  ref : {a[i]!r}\n  test: {b[i]!r}")
    base = "Once upon a time, in a small village by the sea, there lived"
    for name, prompt in [("prefix-1", base), ("prefix-2 (reuse+seq_rm)", base + " an old fisherman who")]:
        r, t = complete(ref, prompt, 32)[0], complete(test, prompt, 32)[0]
        ok &= r == t
        print(f"[{name}] identique={r == t}\n  ref : {r!r}\n  test: {t!r}")
    r = complete(ref, base, 400)
    t = complete(test, base, 400)
    same = r[0] == t[0]
    ok &= same
    print(f"[context shift, n_predict=400] identique={same} ref_len={len(r[0])} test_len={len(t[0])}")
    print(f"  test timings: {json.dumps(t[1])}")
    print("RESULTAT:", "OK" if ok else "ECART")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")))
