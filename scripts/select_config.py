"""Pick each method's hyperparameters from the tuning grid, by the rule written in PILOT.md:
highest mean success over the 16 tuning cells; a difference below 0.01 is a tie, and ties go to the
default (s_min = 8, rtc_beta = 5, te_k = 0.01). Writes grids/selected.json.

    python scripts/select_config.py
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DEFAULT = {"s_min": 8, "rtc_beta": 5.0, "te_k": 0.01}


def parse(label):
    name, _, rest = label.partition(":")
    kw = {}
    for item in filter(None, rest.split(",")):
        k, v = item.split("=")
        kw[k] = float(v)
    return name, kw


def distance_to_default(kw):
    return sum(abs(kw[k] - DEFAULT[k]) / DEFAULT[k] for k in kw)


def main():
    rows = [json.loads(l) for l in Path("results/tune/cells.jsonl").read_text().splitlines() if l.strip()]
    score = defaultdict(list)
    for r in rows:
        score[r["method"]].append(np.mean(r["wins"]))
    by_method = defaultdict(list)
    for label, s in score.items():
        name, kw = parse(label)
        by_method[name].append((float(np.mean(s)), kw, label))
    chosen = {}
    for name, opts in sorted(by_method.items()):
        best = max(o[0] for o in opts)
        tied = [o for o in opts if best - o[0] < 0.01]
        pick = min(tied, key=lambda o: distance_to_default(o[1]))
        kw = {k: (int(v) if k == "s_min" else v) for k, v in pick[1].items()}
        chosen[name] = kw
        print(f"{name:6s} -> {pick[2]:26s} mean {pick[0]:.4f}   (best {best:.4f}; tied: {[o[2] for o in tied]})")
    Path("grids/selected.json").write_text(json.dumps(chosen, indent=2))


if __name__ == "__main__":
    main()
