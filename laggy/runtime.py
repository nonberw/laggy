"""Execution under inference delay: one episode, one method, one delay.

Time is simulated, so the delay is exact and reproducible: a model call made at control step t with
the observation o_t returns its chunk at step t + d. One call is in flight at a time (one accelerator).
Chunk index i of a call made at t refers to step t + i, except for `fwd`, which plans from the
predicted state at t + d and so indexes from there.

Methods (all use the same trained policy, none is retrained for delay):

* ``sync``     stop and think: hold still for d steps while the model runs, then execute s actions.
* ``naive``    asynchronous: keep executing the old chunk while the new one is computed, then jump to
               index d of the new chunk.
* ``te``       temporal ensembling (ACT): call as often as possible (every max(d, 1) steps) and average
               all chunks that cover the current step, oldest weighted most (w = exp(-k * rank)).
* ``rtc``      real-time chunking: like naive, but the new chunk is sampled with guidance towards the
               actions it must agree with (frozen prefix of length d, soft overlap after it).
* ``bid``      bidirectional decoding: sample N chunks, pick the one that is most coherent with the
               previous chunk (backward) and most like the strong policy and least like a weak
               checkpoint (forward contrast).
* ``fwd``      state forwarding: naive, but the observation is first rolled forward d steps with
               constant-velocity extrapolation of the target and the robot's own already-committed
               actions, and the new chunk starts at index 0.
* ``expert``   control, not a method: the scripted expert acting every step on the observation from d
               steps ago (pure transport delay, no chunking). Shows what a perfect reactive controller
               loses.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from . import policy as P
from .envs import DT, EXPERTS, MAX_V, MAX_W, OBS_KEYS, flat

METHODS = ("sync", "naive", "te", "rtc", "bid", "fwd")

# Index of each observation field inside the flat vector.
_SL, _i = {}, 0
for _k, _n in zip(OBS_KEYS, (3, 2, 1, 3, 2, 2, 3, 1)):
    _SL[_k] = slice(_i, _i + _n)
    _i += _n


@dataclass
class Config:
    s_min: int = 8            # execution horizon floor: a new call every s = max(d, s_min) steps
    flow_steps: int = 10
    te_k: float = 0.01        # ACT's default
    rtc_beta: float = 5.0     # RTC paper's default
    bid_n: int = 16
    bid_rho: float = 0.9
    extra: dict = field(default_factory=dict)


def hold_action(grip: float) -> np.ndarray:
    a = np.zeros(5)
    a[4] = grip
    return a


def forward_obs(x: np.ndarray, committed: list[np.ndarray], d: int) -> np.ndarray:
    """Roll a flat observation forward d steps: the robot integrates the actions it has already
    committed to (as the controller does), the target moves at its observed velocity, and a held
    object moves with the gripper."""
    x = x.copy()
    ee = x[_SL["ee_pos"]].copy()
    yaw = float(np.arctan2(x[_SL["ee_yaw"]][0], x[_SL["ee_yaw"]][1]))
    dp = np.zeros(3)
    for a in committed[:d]:
        dp += np.clip(a[:3], -1, 1) * MAX_V * DT
        yaw += float(np.clip(a[3], -1, 1)) * MAX_W * DT
    obj = x[_SL["obj_pos"]].copy()
    rel = x[_SL["obj_rel"]]
    held = np.linalg.norm(rel) < 0.035 and x[_SL["gripper"]][0] < 0.92 and obj[2] > 0.0
    if held:
        obj = obj + dp
    else:
        obj[:2] = obj[:2] + x[_SL["obj_vel"]] * d * DT
    ee = ee + dp
    x[_SL["ee_pos"]] = ee
    x[_SL["ee_yaw"]] = [np.sin(yaw), np.cos(yaw)]
    x[_SL["obj_pos"]] = obj
    x[_SL["obj_rel"]] = obj - ee
    return x


class Runner:
    def __init__(self, method: str, d: int, pol=None, weak=None, cfg: Config | None = None, task: str = ""):
        self.method, self.d, self.pol, self.weak = method, int(d), pol, weak
        self.cfg = cfg or Config()
        self.task = task
        self.s = max(self.d, self.cfg.s_min)
        if method != "expert" and method != "sync" and self.s + self.d > P.H:
            raise ValueError(f"s + d = {self.s + self.d} exceeds the chunk length {P.H}")

    # ------------------------------------------------------------ helpers --
    def _plain(self, x):
        return P.sample(self.pol, x, 1, self.cfg.flow_steps, self.gen)[0]

    def _prev_aligned(self, t_req):
        """The active chunk re-indexed so that entry i is the action planned for step t_req + i."""
        prev = np.zeros((P.H, P.ACT_DIM), np.float32)
        if self.active is None:
            return prev, 0
        t0, ch = self.active
        off = t_req - t0
        n = max(0, P.H - off)
        prev[:n] = ch[off:off + n]
        return prev, n

    def _bid(self, x, t_req):
        c = self.cfg
        strong = P.sample(self.pol, x, c.bid_n, c.flow_steps, self.gen)
        weak = P.sample(self.weak, x, c.bid_n, c.flow_steps, self.gen)
        d = self.d
        prev, n = self._prev_aligned(t_req)
        cost = np.zeros(c.bid_n)
        if self.active is not None and n > d:  # backward coherence over the overlap still to come
            idx = np.arange(d, n)
            w = c.bid_rho ** (idx - d)
            cost += (np.linalg.norm(strong[:, idx] - prev[None, idx], axis=2) * w).sum(1)
        # forward contrast: close to the other strong samples, far from the weak ones (over i >= d)
        fs = strong[:, d:].reshape(c.bid_n, -1)
        fw = weak[:, d:].reshape(c.bid_n, -1)
        pos = np.linalg.norm(fs[:, None] - fs[None], axis=2).sum(1) / max(1, c.bid_n - 1)
        neg = np.linalg.norm(fs[:, None] - fw[None], axis=2).mean(1)
        cost += pos - neg
        return strong[int(np.argmin(cost))]

    def _call(self, x, t_req, committed):
        m = self.method
        if m in ("sync", "naive", "te"):
            return self._plain(x)
        if m == "fwd":
            return self._plain(forward_obs(x, committed, self.d))
        if m == "rtc":
            if self.active is None:
                return self._plain(x)
            prev, n = self._prev_aligned(t_req)
            return P.sample_rtc(self.pol, x, prev, self.d, self.s, self.cfg.flow_steps, self.cfg.rtc_beta, self.gen)
        if m == "bid":
            return self._bid(x, t_req)
        raise ValueError(m)

    # ------------------------------------------------------------ episode --
    def run(self, env, seed: int) -> dict:
        self.gen = torch.Generator().manual_seed(int(seed))
        o = env.reset(seed=seed)
        if self.method == "expert":
            return self._run_expert(env, o)
        if self.method == "te":
            return self._run_te(env, o)
        self.active = None            # (step that chunk index 0 refers to, chunk)
        pending = None                # (step it arrives, step index 0 refers to, chunk)
        grip, t, d, s = -1.0, 0, self.d, self.s
        next_call = 0
        sync_left = 0                 # sync: actions left to execute from the current chunk
        done, info, calls = False, {"success": False}, 0
        while not done:
            x = flat(o)
            if self.method == "sync":
                if sync_left == 0:
                    ch = self._call(x, t, [])
                    calls += 1
                    for _ in range(d):  # the world moves on while the robot waits
                        o, done, info = env.step(hold_action(grip))
                        t += 1
                        if done:
                            break
                    if done:
                        break
                    self.active, sync_left = (t, ch), s
                t0, ch = self.active
                a = ch[t - t0].astype(float)
                sync_left -= 1
            else:
                # Activate an arriving chunk *before* issuing the next call: when s == d both happen on
                # the same step, and the other order would overwrite the arriving chunk unseen.
                if pending is not None and t >= pending[0]:
                    self.active = (pending[1], pending[2])
                    pending = None
                if t == next_call:
                    committed = []
                    if self.active is not None:
                        t0, ch = self.active
                        committed = [ch[min(t + j - t0, P.H - 1)] for j in range(d)]
                    ch = self._call(x, t, committed)
                    calls += 1
                    base = t + d if self.method == "fwd" else t
                    pending = (t + d, base, ch)
                    next_call = t + s
                if pending is not None and t >= pending[0]:
                    self.active = (pending[1], pending[2])
                    pending = None
                if self.active is None:
                    a = hold_action(grip)
                else:
                    t0, ch = self.active
                    a = ch[min(t - t0, P.H - 1)].astype(float)
            a = a.copy()
            a[4] = 1.0 if a[4] > 0 else -1.0
            grip = a[4]
            o, done, info = env.step(a)
            t += 1
        return {"success": bool(info["success"]), "lost": bool(info.get("lost", False)),
                "glitch": bool(info.get("glitch", False)), "steps": t, "calls": calls}

    def _run_te(self, env, o) -> dict:
        d, k = self.d, self.cfg.te_k
        period = max(d, 1)
        chunks = []                   # (arrival step, step index 0 refers to, chunk)
        grip, t, done, info, calls = -1.0, 0, False, {"success": False}, 0
        while not done:
            if t % period == 0:
                chunks.append((t + d, t, self._plain(flat(o))))
                calls += 1
            live = [(b, c) for arr, b, c in chunks if arr <= t and t - b < P.H]
            chunks = [c for c in chunks if t - c[1] < P.H]
            if not live:
                a = hold_action(grip)
            else:
                preds = np.array([c[t - b] for b, c in live])     # oldest first
                w = np.exp(-k * np.arange(len(live)))
                a = (preds * w[:, None]).sum(0) / w.sum()
            a = a.copy()
            a[4] = 1.0 if a[4] > 0 else -1.0
            grip = a[4]
            o, done, info = env.step(a)
            t += 1
        return {"success": bool(info["success"]), "lost": bool(info.get("lost", False)),
                "glitch": bool(info.get("glitch", False)), "steps": t, "calls": calls}

    def _run_expert(self, env, o) -> dict:
        ex = EXPERTS[env.task]()
        hist = [o]
        done, info, t = False, {"success": False}, 0
        while not done:
            seen = hist[max(0, len(hist) - 1 - self.d)]
            o, done, info = env.step(ex.act(seen))
            hist.append(o)
            t += 1
        return {"success": bool(info["success"]), "lost": bool(info.get("lost", False)),
                "glitch": bool(info.get("glitch", False)), "steps": t, "calls": t}
