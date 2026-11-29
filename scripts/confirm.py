"""The confirmatory analysis, frozen with PREREG.md before the confirmatory run. Do not edit after the
prereg tag; anything new goes into scripts/explore.py and is labelled exploratory.

    python scripts/confirm.py [results/confirm/cells.jsonl]

Paired comparisons: an episode is identified by (task, d, v, eps, turn, policy_seed, episode index);
the same identifier under two methods is the same initial state and the same surprise schedule. The
expert does not use a policy, so its policy_seed-0 copy is paired with every policy seed.

Uncertainty: a hierarchical Poisson bootstrap (10,000 draws, fixed RNG seed 0). Each draw gives every
policy seed a Poisson(1) weight, and every episode within it its own Poisson(1) weight.
One-sided p = share of draws with the difference <= 0. Holm-Bonferroni over the 14 tests, alpha = 0.05.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import blind_time, isotonic_dec  # noqa: E402

B, ALPHA, MARGIN = 10_000, 0.05, 0.05
CHUNKED = ["sync", "naive", "te", "rtc", "bid", "fwd"]


def load(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    g = json.loads((Path(path).parent / "grid.json").read_text())
    ep = {}  # (method, task, d, v, eps, turn, ps, i) -> win
    for r in rows:
        for i, w in enumerate(r["wins"]):
            ep[(r["method"], r["task"], r["d"], r["v"], r["eps"], r["turn"], r["policy_seed"], i)] = w
    return rows, g, ep


def paired(ep, g, a, b, task, where):
    """Per policy seed, the vector of win_a - win_b over matched episodes satisfying `where`."""
    out = defaultdict(list)
    for (m, t, d, v, e, tu, ps, i), w in ep.items():
        if m != a or t != task or not where(d, v, e, tu):
            continue
        kb = (b, t, d, v, e, tu, 0 if b == "expert" else ps, i)
        if kb in ep:
            out[ps].append(w - ep[kb])
    if a == "expert":  # expert rows exist only for seed 0: pair them with every policy seed of b
        out = defaultdict(list)
        for (m, t, d, v, e, tu, ps, i), w in ep.items():
            if m != b or t != task or not where(d, v, e, tu):
                continue
            ka = (a, t, d, v, e, tu, 0, i)
            if ka in ep:
                out[ps].append(ep[ka] - w)
    return {k: np.array(v, float) for k, v in out.items()}


def boot(diffs, rng):
    seeds = sorted(diffs)
    est = np.mean(np.concatenate([diffs[s] for s in seeds]))
    draws = np.empty(B)
    for j in range(B):
        ws = rng.poisson(1.0, len(seeds))
        num = den = 0.0
        for s, wseed in zip(seeds, ws):
            if wseed == 0:
                continue
            we = rng.poisson(1.0, len(diffs[s])) * wseed
            num += (we * diffs[s]).sum()
            den += we.sum()
        draws[j] = num / den if den > 0 else np.nan
    draws = draws[~np.isnan(draws)]
    return est, draws


def collapse_rmse(rows, g, task, method, var):
    sel = [r for r in rows if r["task"] == task and r["method"] == method]
    s_min = int({**g["config"], **g["method_config"].get(method, {})}.get("s_min", 8))
    x_of = {
        "Pi_v": lambda r: r["v"] * blind_time(method, r["d"], s_min) / r["eps"],
        "v_tau": lambda r: r["v"] * blind_time(method, r["d"], s_min),
    }[var]
    err = n = 0.0
    for e_out in sorted({r["eps"] for r in sel}):
        tr = [r for r in sel if r["eps"] != e_out]
        te = [r for r in sel if r["eps"] == e_out]
        f = isotonic_dec(np.array([x_of(r) for r in tr]), np.array([np.mean(r["wins"]) for r in tr]),
                         np.array([r["n"] for r in tr], float))
        for r in te:
            err += r["n"] * (f(x_of(r)) - np.mean(r["wins"])) ** 2
            n += r["n"]
    return float(np.sqrt(err / n))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results/confirm/cells.jsonl"
    rows, g, ep = load(path)
    rng = np.random.default_rng(0)
    tests = []  # (id, description, p, estimate, ci, extra)

    # H1: tolerance collapse. One sign test over 12 (task, method) pairs.
    wins, detail = 0, []
    for task in g["tasks"]:
        for m in CHUNKED:
            a, b = collapse_rmse(rows, g, task, m, "Pi_v"), collapse_rmse(rows, g, task, m, "v_tau")
            wins += a < b
            detail.append(f"{task}/{m}: Pi_v {a:.3f} vs v*tau {b:.3f}")
    from math import comb
    p_h1 = sum(comb(12, k) for k in range(wins, 13)) / 2 ** 12
    tests.append(("H1", f"Pi_v = v tau / eps collapses better than v tau in {wins}/12 pairs (need >= 10)",
                  p_h1, wins, None, detail, wins >= 10))

    def one_sided(hid, desc, a, b, task, where):
        d = paired(ep, g, a, b, task, where)
        est, draws = boot(d, rng)
        p = float(np.mean(draws <= 0))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        per_seed = {s: round(float(v.mean()), 3) for s, v in d.items()}
        tests.append((hid, desc, p, est, (lo, hi), per_seed, None))

    # H2: surprise rate is practically irrelevant for async methods (TOST, margin 0.05), per task.
    for task in g["tasks"]:
        diffs = defaultdict(list)
        for m in ["naive", "rtc", "bid", "fwd"]:
            for (mm, t, d, v, e, tu, ps, i), w in ep.items():
                if mm == m and t == task and tu == 0.0 and d >= 4:
                    k3 = (m, t, d, v, e, 3.0, ps, i)
                    if k3 in ep:
                        diffs[ps].append(w - ep[k3])
        d = {k: np.array(v, float) for k, v in diffs.items()}
        est, draws = boot(d, rng)
        p = max(float(np.mean(draws <= -MARGIN)), float(np.mean(draws >= MARGIN)))
        lo, hi = np.percentile(draws, [5, 95])
        tests.append((f"H2-{task}", f"{task}: |success(turn 0) - success(turn 3)| < {MARGIN} for async methods, d >= 4 (TOST)",
                      p, est, (lo, hi), None, None))

    for task in g["tasks"]:
        one_sided(f"H3-{task}", f"{task}: naive > reactive expert at d = 12", "naive", "expert", task,
                  lambda d, v, e, tu: d == 12)
    one_sided("H4-tag", "tag: fwd > naive at d >= 8", "fwd", "naive", "tag", lambda d, v, e, tu: d >= 8)
    for task in g["tasks"]:
        for m in ["te", "rtc", "bid"]:
            one_sided(f"H5-{task}-{m}", f"{task}: naive > {m} at d >= 2", "naive", m, task,
                      lambda d, v, e, tu: d >= 2)
    for task in g["tasks"]:
        one_sided(f"H6-{task}", f"{task}: naive > sync at v = 0.16, d >= 4", "naive", "sync", task,
                  lambda d, v, e, tu: v == 0.16 and d >= 4)

    # Holm-Bonferroni
    order = sorted(range(len(tests)), key=lambda k: tests[k][2])
    m_tests, reject, still = len(tests), {}, True
    for rank, k in enumerate(order):
        thr = ALPHA / (m_tests - rank)
        still = still and tests[k][2] <= thr
        reject[k] = still
    print(f"{len(tests)} confirmatory tests, Holm alpha = {ALPHA}\n")
    for k, (hid, desc, p, est, ci, extra, _) in enumerate(tests):
        ci_s = f"  CI [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci is not None else ""
        est_s = f"{est:+.3f}" if hid != "H1" else f"{est}/12"
        print(f"{hid:14s} {'SUPPORTED' if reject[k] else 'not supported':14s} p={p:.4f}  est={est_s}{ci_s}")
        print(f"               {desc}")
        if isinstance(extra, dict):
            print(f"               per policy seed: {extra}")
        elif isinstance(extra, list):
            for line in extra:
                print(f"               {line}")
    glitch = sum(sum(r.get("glitch", [])) for r in rows)
    print(f"\nglitch episodes (counted as failures): {glitch} of {sum(r['n'] for r in rows)}")


if __name__ == "__main__":
    main()
