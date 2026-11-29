"""Restartable grid runner. Each finished cell is one line in results/<name>/cells.jsonl, so a crash or
a sleeping laptop loses at most the cells in flight; rerunning the same command skips what is done.

    python scripts/run.py <grid.json> [workers]

grid.json: {"name": ..., "seed_base": ..., "episodes": ..., "tasks": [...], "methods": [...],
            "delays": [...], "speeds": [...], "eps": [...], "turns": [...], "policy_seeds": [...],
            "config": {Config fields}}
Episode seeds are seed_base + i, the same for every method, delay and policy seed, so all comparisons
are paired by initial state and surprise schedule.
"""

import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_cache = {}


def _models(task, ps):
    from laggy import policy as P

    key = (task, ps)
    if key not in _cache:
        _cache[key] = (P.load(f"models/{task}_s{ps}.pt"), P.load(f"models/{task}_s{ps}_weak.pt"))
    return _cache[key]


def cell(job):
    import torch

    torch.set_num_threads(1)
    from laggy.envs import make
    from laggy.runtime import Config, Runner

    g, (task, label, d, v, eps, turn, ps) = job
    pol, weak = _models(task, ps)
    env = make(task, v, eps, turn=turn)
    m, cfg = parse_method(label, g)
    r = Runner(m, d, pol, weak, cfg, task)
    t = time.perf_counter()
    eps_res = [r.run(env, g["seed_base"] + i) for i in range(g["episodes"])]
    env.close()
    return {"task": task, "method": label, "d": d, "v": v, "eps": eps, "turn": turn, "policy_seed": ps,
            "n": len(eps_res), "wins": [int(x["success"]) for x in eps_res],
            "lost": [int(x["lost"]) for x in eps_res], "glitch": [int(x["glitch"]) for x in eps_res], "steps": [x["steps"] for x in eps_res],
            "sec": round(time.perf_counter() - t, 1)}


def parse_method(label, g):
    """'rtc' or 'rtc:s_min=4,rtc_beta=1'. Overrides apply on top of g['config'] and g['method_config'][name]."""
    from laggy.runtime import Config

    name, _, rest = label.partition(":")
    kw = dict(g.get("config", {}))
    kw.update(g.get("method_config", {}).get(name, {}))
    for item in filter(None, rest.split(",")):
        k, v = item.split("=")
        kw[k] = type(getattr(Config(), k))(float(v)) if k != "extra" else v
    return name, Config(**kw)


def key_of(r):
    return (r["task"], r["method"], r["d"], r["v"], r["eps"], r["turn"], r["policy_seed"])


def main():
    g = json.loads(Path(sys.argv[1]).read_text())
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    out = Path("results") / g["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "grid.json").write_text(json.dumps(g, indent=2))
    path = out / "cells.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                done.add(key_of(json.loads(line)))
    combos = []
    for task, m, d, v, e, tu, ps in itertools.product(g["tasks"], g["methods"], g["delays"], g["speeds"],
                                                     g["eps"], g["turns"], g["policy_seeds"]):
        k = (task, m, d, v, e, tu, ps)
        if m == "expert" and ps != g["policy_seeds"][0]:
            continue  # the scripted expert does not use the policy: one copy, paired with every seed
        if k not in done:
            combos.append(k)
    # Heaviest methods first, so the pool's tail is short.
    order = {"bid": 0, "rtc": 1, "te": 2, "fwd": 3, "naive": 4, "sync": 5, "expert": 6}
    combos.sort(key=lambda k: order.get(k[1].split(":")[0], 9))
    total = len(combos) + len(done)
    print(f"{len(done)}/{total} cells done, {len(combos)} to go", flush=True)
    t0 = time.perf_counter()
    with Pool(workers, maxtasksperchild=50) as p, open(path, "a") as f:
        for i, r in enumerate(p.imap_unordered(cell, [(g, k) for k in combos]), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 20 == 0 or i == len(combos):
                el = time.perf_counter() - t0
                print(f"  {len(done) + i}/{total}  {el / 60:.0f} min, eta {el / i * (len(combos) - i) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
