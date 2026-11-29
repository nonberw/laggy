"""Collect expert demos for both tasks: python scripts/collect.py [episodes]"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from laggy.data import collect, save

n = int(sys.argv[1]) if len(sys.argv) > 1 else 600
for task in ("tag", "conveyor"):
    t = time.perf_counter()
    d = collect(task, n, seed=1, log=print)
    save(f"data/{task}_demos.npz", d)
    print(f"{task}: {len(d['lengths'])} demos, {len(d['act'])} samples, expert {d['success']:.1%}, {time.perf_counter()-t:.0f}s", flush=True)
