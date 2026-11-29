import numpy as np
import pytest
import torch

from laggy import policy as P
from laggy.envs import EXPERTS, OBS_KEYS, flat, make
from laggy.runtime import Config, Runner, forward_obs


@pytest.mark.parametrize("task", ["tag", "conveyor"])
def test_expert_solves_task(task):
    env = make(task, 0.12, 0.018, turn=1.0)
    ex = EXPERTS[task]()
    wins = 0
    for ep in range(3):
        o, done = env.reset(seed=ep), False
        while not done:
            o, done, info = env.step(ex.act(o))
        wins += info["success"]
    assert wins == 3


@pytest.mark.parametrize("task", ["tag", "conveyor"])
def test_surprise_schedule_does_not_depend_on_actions(task):
    """Episodes are paired across methods: the same seed must give the same world, whatever the robot does."""
    env = make(task, 0.1, 0.018, turn=5.0)
    traj = []
    for policy in (lambda o: np.zeros(5), lambda o: np.array([0.3, -0.2, -0.5, 0.0, -1.0])):
        o = env.reset(seed=3)
        vel = []
        for _ in range(60):
            o, done, _ = env.step(policy(o))
            vel.append(o["obj_vel"].copy())
        traj.append(np.array(vel))
    if task == "tag":  # the disc is kinematic, so its velocity history must match exactly
        assert np.allclose(traj[0], traj[1])
    else:  # the belt speed schedule is what must match; the robot never touches the cube here
        assert np.allclose(traj[0], traj[1], atol=1e-3)


def test_obs_layout():
    env = make("tag", 0.1, 0.018)
    assert flat(env.reset(seed=0)).shape == (17,)
    assert OBS_KEYS[0] == "ee_pos"


def test_rtc_weights():
    w = P.rtc_weights(d=4, s=8, chunk=32)
    assert np.all(w[:4] == 1) and np.all(w[24:] == 0)
    assert np.all(np.diff(w[4:24]) <= 0) and 0 < w[4] <= 1


class _Constant(torch.nn.Module):
    """A fake policy whose chunks always say 'move +x'; enough to check the scheduler."""

    obs_dim, chunk, act_dim = 17, P.H, P.ACT_DIM

    def forward(self, x, tau, obs):
        target = torch.zeros_like(x)
        target[..., 0] = 1.0
        target[..., 4] = -1.0
        return (target - x) / max(1e-3, 1 - float(tau[0]))


@pytest.mark.parametrize("method", ["naive", "rtc", "fwd"])
@pytest.mark.parametrize("d", [3, 8, 12])
def test_async_chunks_actually_arrive(method, d):
    """Regression: with s == d the next call and the arrival land on the same step; the arriving chunk
    used to be overwritten before activation, so the robot held still forever."""
    env = make("tag", 0.0, 0.018)
    r = Runner(method, d, _Constant(), _Constant(), Config(s_min=8), "tag")
    x0 = env.reset(seed=0)["ee_pos"][0]
    r.run(env, seed=0)
    assert env.ee()[0][0] > x0 + 0.05  # it moved in +x


def test_forward_obs_moves_target_and_robot():
    env = make("tag", 0.1, 0.018)
    x = flat(env.reset(seed=1))
    a = np.array([1.0, 0, 0, 0, -1])
    y = forward_obs(x, [a] * 5, 5)
    assert np.isclose(y[0] - x[0], 5 * 0.25 * 0.02)               # ee moved by the committed actions
    assert np.allclose(y[6:8] - x[6:8], x[11:13] * 5 * 0.02, atol=1e-6)  # target moved at its velocity


def test_cube_floor_contact_is_stiff():
    """Regression for the ejection bug: pressing the gripper down onto the largest cube must neither
    sink it into the floor nor shoot it out (the soft default contact sank it 7.6 mm, then 6 m/s)."""
    import mujoco

    env = make("conveyor", 0.0, 0.010)  # half-size 3 cm, the largest cube
    env.reset(seed=1)
    q, dv = env.cube_jnt.qposadr[0], env.cube_jnt.dofadr[0]
    env.data.qpos[q:q + 3] = [0.40, 0.0, env.half]
    env.data.qvel[dv:dv + 6] = 0
    env.belt[:] = 0
    mujoco.mj_forward(env.model, env.data)
    min_z, max_v = 9.0, 0.0
    for t in range(200):
        ee, _ = env.ee()
        tgt = np.array([0.40, 0.02, 0.0 if t < 120 else 0.2])  # a finger right over the cube
        a = np.zeros(5)
        a[:3] = np.clip(8 * (tgt - ee), -0.25, 0.25) / 0.25
        a[4] = -1
        _, _, info = env.step(a)
        pos, _, vel = env.cube()
        min_z, max_v = min(min_z, pos[2]), max(max_v, np.abs(vel).max())
    assert env.half - min_z < 0.002
    assert max_v < 1.0 and not info["glitch"]
