"""Tables and the scaling-variable comparison for a results/<name>/cells.jsonl file.

    python scripts/analyze.py <name>

Blind time. A chunked controller acts on an observation that is d steps old when the chunk arrives
and d + s - 1 steps old when the chunk is replaced, so the mean staleness of executed actions is
tau = (d + (s - 1) / 2) * DT for sync, naive, rtc and bid. For te a fresh chunk is folded in every
max(d, 1) steps, but the weights favour the oldest, so it uses the same formula with s = max(d, 1)
(a lower bound). For fwd the obs is rolled forward d steps, so only the open-loop part counts:
tau = ((s - 1) / 2) * DT. For the reactive expert, tau = d * DT.

Candidate scaling variables (eps = tolerance):
    Pi_v = v * tau / eps                          all motion during the blind time
    Pi_s = v * tau * (1 - exp(-lambda tau)) / eps  only the part a surprise makes unpredictable

The test: pool all cells of one method and task, fit success as one monotone (isotonic, decreasing)
function of Pi, and score it by leave-one-group-out error, where a group is one (eps, turn) pair.
The variable with the lower held-out error is the better collapse.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

DT = 0.02


def load(name):
    rows = [json.loads(l) for l in (Path("results") / name / "cells.jsonl").read_text().splitlines() if l.strip()]
    g = json.loads((Path("results") / name / "grid.json").read_text())
    for r in rows:
        name, _, rest = r["method"].partition(":")
        kw = {**g.get("config", {}), **g.get("method_config", {}).get(name, {})}
        for item in filter(None, rest.split(",")):
            k, v = item.split("=")
            kw[k] = float(v)
        r["succ"] = float(np.mean(r["wins"]))
        r["tau"] = blind_time(name, r["d"], int(kw.get("s_min", 8)))
    return rows, g


def blind_time(method, d, s_min):
    if method == "expert":
        return d * DT
    if method == "te":
        return (d + (max(d, 1) - 1) / 2) * DT
    s = max(d, s_min)
    if method == "fwd":
        return (s - 1) / 2 * DT
    return (d + (s - 1) / 2) * DT


def pis(r):
    v, tau, eps, lam = r["v"], r["tau"], r["eps"], r["turn"]
    return {"Pi_v": v * tau / eps, "Pi_s": v * tau * (1 - np.exp(-lam * tau)) / eps}


def isotonic_dec(x, y, w):
    """Weighted decreasing isotonic regression (pool adjacent violators); returns a predictor."""
    o = np.argsort(x)
    xs, ys, ws = x[o], -y[o], w[o]
    blocks = [[ys[i], ws[i], [i]] for i in range(len(xs))]
    out = []
    for b in blocks:
        out.append(b)
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            y2, w2, i2 = out.pop()
            y1, w1, i1 = out.pop()
            out.append([(y1 * w1 + y2 * w2) / (w1 + w2), w1 + w2, i1 + i2])
    fit = np.empty(len(xs))
    for yb, _, idx in out:
        fit[idx] = -yb
    return lambda q: np.interp(q, xs, fit)


def collapse_score(rows, var):
    """Leave-one-(eps, turn)-group-out RMSE of a single decreasing curve in `var`."""
    groups = sorted({(r["eps"], r["turn"]) for r in rows})
    if len(groups) < 2:
        return float("nan")
    err, n = 0.0, 0
    for gk in groups:
        tr = [r for r in rows if (r["eps"], r["turn"]) != gk]
        te = [r for r in rows if (r["eps"], r["turn"]) == gk]
        x = np.array([pis(r)[var] for r in tr]); y = np.array([r["succ"] for r in tr]); w = np.array([r["n"] for r in tr])
        f = isotonic_dec(x, y, w)
        for r in te:
            err += r["n"] * (f(pis(r)[var]) - r["succ"]) ** 2
            n += r["n"]
    return float(np.sqrt(err / n))


def main():
    name = sys.argv[1]
    rows, g = load(name)
    base = ["expert", "sync", "naive", "te", "rtc", "bid", "fwd"]
    labels = sorted({r["method"] for r in rows}, key=lambda m: (base.index(m.split(":")[0]) if m.split(":")[0] in base else 99, m))
    methods = labels
    for task in g["tasks"]:
        for turn in g["turns"]:
            sub = [r for r in rows if r["task"] == task and r["turn"] == turn]
            cols = sorted({(r["d"], r["v"]) for r in sub})
            print(f"\n== {task}, turn = {turn}/s  (success, averaged over eps and policy seeds)")
            print("method                 " + " ".join(f"d{d:>2}/v{v:.2f}" for d, v in cols))
            for m in methods:
                cell = defaultdict(list)
                for r in sub:
                    if r["method"] == m:
                        cell[(r["d"], r["v"])].append(r["succ"])
                print(f"{m:22s} " + " ".join(f"{np.mean(cell[c]) if cell[c] else float('nan'):10.2f}" for c in cols))
    print("\n== collapse: leave-one-(eps, turn)-out RMSE of one monotone curve (lower = better collapse)")
    for task in g["tasks"]:
        for m in methods:
            sub = [r for r in rows if r["task"] == task and r["method"] == m]
            print(f"{task:9s} {m:22s} Pi_v {collapse_score(sub, 'Pi_v'):.3f}   Pi_s {collapse_score(sub, 'Pi_s'):.3f}")


if __name__ == "__main__":
    main()
