"""A small flow-matching action-chunk policy, plus the three samplers the execution methods need.

The network v(x_tau, tau, obs) predicts the velocity of a straight path from Gaussian noise (tau = 0) to
an action chunk (tau = 1), the convention used by pi0 and by the RTC paper. Sampling is Euler
integration in `steps` steps.

* `sample`: plain sampling, a batch of independent chunks.
* `sample_rtc`: real-time chunking (Black, Galliker, Levine 2025, Algorithm 1). The first `d` actions
  are pinned to the previous chunk, the overlap after them is pulled towards it with exponentially
  decaying weights, and the pull is applied as guidance through the denoiser's Jacobian
  (a vector-Jacobian product), clipped at beta.
* BID (Liu et al. 2024) needs only `sample` from a strong and a weak checkpoint; the selection rule
  lives in `runtime.py`.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn

H = 32       # chunk length, 0.64 s at 50 Hz
ACT_DIM = 5


class FlowPolicy(nn.Module):
    def __init__(self, obs_dim: int, chunk: int = H, act_dim: int = ACT_DIM, hidden: int = 512, depth: int = 4):
        super().__init__()
        self.obs_dim, self.chunk, self.act_dim = obs_dim, chunk, act_dim
        self.register_buffer("mu", torch.zeros(obs_dim))
        self.register_buffer("sd", torch.ones(obs_dim))
        d_in = obs_dim + chunk * act_dim + 32
        layers = []
        for i in range(depth):
            layers += [nn.Linear(d_in if i == 0 else hidden, hidden), nn.LayerNorm(hidden), nn.GELU()]
        layers.append(nn.Linear(hidden, chunk * act_dim))
        self.net = nn.Sequential(*layers)
        self.register_buffer("freqs", torch.exp(torch.linspace(0, math.log(100.0), 16)))

    def forward(self, x, tau, obs):
        """x: (B, H, A) noisy chunk, tau: (B,), obs: (B, obs_dim) raw. Returns velocity (B, H, A)."""
        o = (obs - self.mu) / self.sd
        t = tau[:, None] * self.freqs[None]
        temb = torch.cat([torch.sin(t), torch.cos(t)], 1)
        h = torch.cat([o, x.flatten(1), temb], 1)
        return self.net(h).view(-1, self.chunk, self.act_dim)


def windows(eps, chunk=H):
    """(obs_t, actions t..t+chunk-1); past the end the last action repeats (the robot holds still)."""
    X, Y = [], []
    for obs, act in eps:
        pad = np.concatenate([act, np.repeat(act[-1:], chunk, 0)])
        idx = np.arange(len(act))[:, None] + np.arange(chunk)[None]
        X.append(obs)
        Y.append(pad[idx])
    return np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32)


def train(eps, out_path, steps: int = 30_000, batch: int = 512, lr: float = 3e-4, seed: int = 0,
          weak_frac: float = 0.05, device: str | None = None, log=print) -> dict:
    """Trains one policy. Also saves a weak checkpoint at `weak_frac` of training (BID's weak model)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    X, Y = windows(eps)
    pol = FlowPolicy(X.shape[1]).to(device)
    pol.mu[:] = torch.as_tensor(X.mean(0))
    pol.sd[:] = torch.as_tensor(X.std(0) + 1e-3)
    Xt, Yt = torch.as_tensor(X, device=device), torch.as_tensor(Y, device=device)
    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    g = torch.Generator(device=device).manual_seed(seed)
    t0, weak_step = time.perf_counter(), max(1, int(steps * weak_frac))
    for s in range(steps):
        i = torch.randint(0, len(X), (batch,), device=device, generator=g)
        x1 = Yt[i]
        x0 = torch.randn(x1.shape, device=device, generator=g)
        tau = torch.rand(batch, device=device, generator=g)
        xt = tau[:, None, None] * x1 + (1 - tau[:, None, None]) * x0
        loss = ((pol(xt, tau, Xt[i]) - (x1 - x0)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if s + 1 == weak_step:
            _save(pol, str(out_path).replace(".pt", "_weak.pt"), s + 1, len(eps))
        if log and (s + 1) % max(1, steps // 10) == 0:
            log(f"  step {s + 1}/{steps}  loss {loss.item():.4f}  {time.perf_counter() - t0:.0f}s")
    _save(pol, out_path, steps, len(eps))
    return {"demos": len(eps), "samples": len(X), "seconds": time.perf_counter() - t0, "final_loss": loss.item()}


def _save(pol, path, step, demos):
    torch.save({"model": {k: v.detach().cpu() for k, v in pol.state_dict().items()}, "obs_dim": pol.obs_dim,
                "chunk": pol.chunk, "act_dim": pol.act_dim, "step": step, "demos": demos}, path)


def load(path, device="cpu") -> FlowPolicy:
    ck = torch.load(path, map_location=device, weights_only=False)
    pol = FlowPolicy(ck["obs_dim"], ck["chunk"], ck["act_dim"]).to(device)
    pol.load_state_dict(ck["model"])
    pol.eval()
    return pol


@torch.no_grad()
def sample(pol: FlowPolicy, obs: np.ndarray, n: int = 1, steps: int = 10, gen: torch.Generator | None = None) -> np.ndarray:
    o = torch.as_tensor(obs, dtype=torch.float32)[None].expand(n, -1)
    x = torch.randn(n, pol.chunk, pol.act_dim, generator=gen)
    for k in range(steps):
        tau = torch.full((n,), k / steps)
        x = x + pol(x, tau, o) / steps
    return x.numpy()


def rtc_weights(d: int, s: int, chunk: int = H) -> np.ndarray:
    """RTC's soft mask: 1 on the frozen prefix (i < d), exponential decay over the rest of the overlap
    (d <= i < H - s), 0 where the new chunk has nothing to agree with."""
    w = np.zeros(chunk)
    w[:d] = 1.0
    for i in range(d, chunk - s):
        c = (chunk - s - i) / (chunk - s - d + 1)
        w[i] = c * (math.exp(c) - 1) / (math.e - 1)
    return w


def sample_rtc(pol: FlowPolicy, obs: np.ndarray, prev: np.ndarray, d: int, s: int, steps: int = 10,
               beta: float = 5.0, gen: torch.Generator | None = None) -> np.ndarray:
    """prev: (H, A) previous chunk re-indexed to the new chunk's time base (entries past its end are
    ignored because their weight is 0)."""
    o = torch.as_tensor(obs, dtype=torch.float32)[None]
    Y = torch.as_tensor(prev, dtype=torch.float32)[None]
    W = torch.as_tensor(rtc_weights(d, s, pol.chunk), dtype=torch.float32)[None, :, None]
    x = torch.randn(1, pol.chunk, pol.act_dim, generator=gen)
    for k in range(steps):
        tau_f = k / steps
        tau = torch.full((1,), tau_f)
        xg = x.detach().requires_grad_(True)
        with torch.enable_grad():
            v = pol(xg, tau, o)
            x1_hat = xg + (1 - tau_f) * v
            err = ((Y - x1_hat) * W).detach()
            g, = torch.autograd.grad(x1_hat, xg, grad_outputs=err)
        r2 = (1 - tau_f) ** 2 / (tau_f ** 2 + (1 - tau_f) ** 2)
        lam = beta if tau_f == 0 else min(beta, (1 - tau_f) / (tau_f * r2))
        x = (x + (v.detach() + lam * g) / steps).detach()
    return x.numpy()[0]
