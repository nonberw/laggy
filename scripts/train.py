"""Train flow policies: python scripts/train.py <task> <seed> [steps]"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from laggy import data, policy

task, seed = sys.argv[1], int(sys.argv[2])
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 30_000
eps = data.load(f"data/{task}_demos.npz")
info = policy.train(eps, f"models/{task}_s{seed}.pt", steps=steps, seed=seed)
print(json.dumps(info))
