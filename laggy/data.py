"""Expert demonstrations, recorded with zero inference delay (as every real dataset is).

Speed and tolerance are drawn per episode from ranges a bit wider than the test grid, so the test
cells are interpolation for the policy, not extrapolation. DART-style noise is added to the *executed*
motion channels while the *recorded* action stays the expert's clean one, so the data also shows how to
recover from small mistakes.
"""

from __future__ import annotations

import numpy as np

from .envs import EXPERTS, OBS_KEYS, flat, make

SPEED_RANGE = (0.0, 0.18)
EPS_RANGE = (0.008, 0.027)
TURN_RANGE = (0.0, 4.0)


def collect(task: str, episodes: int, seed: int = 0, noise: float = 0.1, log=None) -> dict:
    rng = np.random.default_rng(seed)
    O, A, E, succ = [], [], [], []
    env_cache = {}
    expert = EXPERTS[task]()
    for ep in range(episodes):
        v = float(rng.uniform(*SPEED_RANGE))
        eps = float(rng.uniform(*EPS_RANGE))
        # The conveyor scene bakes the cube size into the model, so cache one env per tolerance bin.
        key = round(eps, 3)
        if key not in env_cache:
            env_cache[key] = make(task, v, key)
        env = env_cache[key]
        env.speed = v
        env.turn = float(rng.uniform(*TURN_RANGE))
        o = env.reset(seed=seed * 1_000_003 + ep)
        obs, act = [], []
        done, info = False, {"success": False}
        while not done:
            a = expert.act(o)
            run = a.copy()
            if noise > 0:
                run[:4] = np.clip(run[:4] + rng.normal(0, noise, 4), -1, 1)
            obs.append(flat(o))
            act.append(a.astype(np.float32))
            o, done, info = env.step(run)
        succ.append(info["success"])
        if info["success"]:
            O.append(np.stack(obs))
            A.append(np.stack(act))
            E.append(ep)
        if log and (ep + 1) % max(1, episodes // 10) == 0:
            log(f"  {task}: {ep + 1}/{episodes} episodes, expert success {np.mean(succ):.1%}")
    lengths = np.array([len(a) for a in A])
    return {"obs": np.concatenate(O), "act": np.concatenate(A), "lengths": lengths, "episodes": np.array(E),
            "success": float(np.mean(succ)), "keys": np.array(OBS_KEYS)}


def save(path, d: dict):
    np.savez_compressed(path, **d)


def load(path) -> list[tuple[np.ndarray, np.ndarray]]:
    z = np.load(path)
    out, i = [], 0
    for n in z["lengths"]:
        out.append((z["obs"][i:i + n], z["act"][i:i + n]))
        i += n
    return out
