"""Pilot grid on calibration seeds (never used for the confirmatory run).
python scripts/pilot.py <task> <methods,> <delays,> <speeds,> <eps,> <episodes> [s_min] [workers] [turns,]"""
import sys, time, itertools, json
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CAL_SEED = 900_000

def cell(args):
    import torch
    torch.set_num_threads(1)
    from laggy import policy as P
    from laggy.envs import make
    from laggy.runtime import Runner, Config
    task, m, d, v, eps, n, s_min, turn = args
    pol = P.load(f"models/{task}_s0.pt"); weak = P.load(f"models/{task}_s0_weak.pt")
    env = make(task, v, eps, turn=turn)
    r = Runner(m, d, pol, weak, Config(s_min=s_min), task)
    t = time.perf_counter()
    res = [r.run(env, CAL_SEED + i) for i in range(n)]
    return dict(task=task, method=m, d=d, v=v, eps=eps, n=n, s_min=s_min, turn=turn,
                success=sum(x["success"] for x in res) / n, lost=sum(x["lost"] for x in res) / n,
                sec=round(time.perf_counter() - t, 1))

if __name__ == "__main__":
    task = sys.argv[1]
    methods = sys.argv[2].split(","); ds = [int(x) for x in sys.argv[3].split(",")]
    vs = [float(x) for x in sys.argv[4].split(",")]; es = [float(x) for x in sys.argv[5].split(",")]
    n = int(sys.argv[6]); s_min = int(sys.argv[7]) if len(sys.argv) > 7 else 8
    workers = int(sys.argv[8]) if len(sys.argv) > 8 else 4
    turns = [float(x) for x in sys.argv[9].split(",")] if len(sys.argv) > 9 else [0.0]
    jobs = [(task, m, d, v, e, n, s_min, tu) for m, d, v, e, tu in itertools.product(methods, ds, vs, es, turns)]
    out = Path("results/pilot"); out.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as p, open(out / f"{task}.jsonl", "a") as f:
        for r in p.imap_unordered(cell, jobs):
            print(f"{r['method']:7s} d={r['d']:2d} turn={r['turn']:.1f} v={r['v']:.2f} eps={r['eps']:.3f} s={s_min} succ={r['success']:.2f} lost={r['lost']:.2f} {r['sec']}s", flush=True)
            f.write(json.dumps(r) + "\n")
