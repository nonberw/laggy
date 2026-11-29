"""Two moving-target tasks for the SPUD / ARMageddon arm, both at 50 Hz with Cartesian velocity actions.

    action = [vx, vy, vz, yaw_rate, grip], each in [-1, 1]; grip > 0 closes the fingers

* ``conveyor``: a cube rides a belt across the table at speed v. Pick it up (lift it 6 cm and hold
  for 10 steps) before it leaves the workspace. Tolerance knob: the cube half-size h. The fingers open
  to a 8 cm gap, so the lateral slack per side is eps = 0.04 - h.
* ``tag``: a disc slides over the table at speed v and bounces off the walls of a box. Touch it: put
  the gripper within eps of its centre (xy) and below 3 cm. Tolerance knob: eps itself.

Unpredictability knob ``turn``: surprises arrive as a Poisson process at this rate (per second). On
``tag`` the disc turns to a new random heading; on ``conveyor`` the belt jumps to a new speed in
[0.25, 1.75] x v. The observation always shows the current velocity, so between surprises the
target's motion is fully predictable.

Both tasks are built so that the speed v changes how hard it is to *track* the target, not how far
the arm must travel: the conveyor cube is spawned so that it crosses the middle of the table about one
second after the start, whatever its speed.

The controller is the one from SPUD (`spud.manip.PickEnv`): the action is integrated into a target
gripper pose (pointing down) and ARMageddon's IK is solved every tick, warm-started from the last
solution, with gravity compensation on the arm.
"""

from __future__ import annotations

import mujoco
import numpy as np

OPEN = 0.04  # finger joint value = half-gap between the pads
DT = 0.02
MAX_V, MAX_W = 0.25, 1.5
LIFT = 0.06
TAG_BOX = np.array([[0.28, -0.20], [0.52, 0.20]])


def gripper_down(yaw: float) -> np.ndarray:
    from armageddon.kinematics import rotation

    return rotation(np.array([0.0, 0.0, 1.0]), yaw) @ rotation(np.array([0.0, 1.0, 0.0]), np.pi)


def scene_xml(task: str, half: float = 0.02) -> str:
    from armageddon import default_arm
    from armageddon.mjcf import ARM_MATERIALS, arm_actuators, arm_xml

    chain = default_arm()
    if task == "conveyor":
        obj = f"""    <body name="cube" pos="0.4 0 {half}">
      <freejoint/>
      <geom name="cube" type="box" size="{half} {half} {half}" rgba="1 0.45 0.1 1" mass="0.05"
            contype="1" conaffinity="1" condim="4" friction="1.2 0.02 0.002" solref="0.005 1"/>
    </body>"""
        # The belt drives the cube with a friction-like force (see `_belt`), so the floor itself must
        # not hold it back: an explicit contact pair makes cube-floor nearly frictionless. A pair does not
        # inherit the geoms' solref, so it gets the cube's stiff one explicitly: with the default (0.02) a
        # finger pressing the cube into the floor sank it 8 mm and it sprang out at up to 6 m/s.
        contact = """  <contact><pair geom1="floor" geom2="cube" friction="0.02 0.02 0.005 0.0001 0.0001" condim="3" solref="0.005 1" solimp="0.95 0.99 0.001"/></contact>"""
    else:
        obj = """    <body name="target" mocap="true" pos="0.4 0 0.001">
      <geom type="cylinder" size="0.03 0.001" rgba="0.1 1 0.6 0.7" contype="0" conaffinity="0"/>
    </body>"""
        contact = ""
    return f"""<mujoco model="laggy_{task}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual><global offwidth="640" offheight="480"/>
    <headlight ambient="0.35 0.35 0.4" diffuse="0.5 0.5 0.55" specular="0.1 0.1 0.1"/><quality shadowsize="2048"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.16 0.09 0.32" rgb2="0.01 0.01 0.04" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.13 0.12 0.2" rgb2="0.08 0.08 0.13" width="256" height="256" mark="edge" markrgb="0.45 0.3 0.9"/>
    <material name="floor" texture="grid" texrepeat="8 8" reflectance="0.1"/>
{ARM_MATERIALS}
  </asset>
  <default><joint damping="3" armature="0.01"/><geom contype="1" conaffinity="0"/></default>
  <worldbody>
    <light pos="0.6 -0.6 2.2" dir="-0.3 0.3 -1" diffuse="0.9 0.85 1" castshadow="true"/>
    <geom name="floor" type="plane" size="2 2 0.1" material="floor" contype="0" conaffinity="1" condim="3" friction="1 0.02 0.002"/>
    <camera name="front" pos="1.05 0 0.62" xyaxes="0 1 0 -0.5 0 0.866" fovy="48"/>
{arm_xml(chain, gripper="parallel")}
{obj}
  </worldbody>
{contact}
  <actuator>
{arm_actuators(chain, gripper="parallel")}
  </actuator>
</mujoco>"""


class LagEnv:
    """Shared arm, controller and episode bookkeeping. Subclasses define the target."""

    task = ""
    episode_seconds = 8.0

    def __init__(self, speed: float = 0.1, eps: float = 0.02, seed: int = 0, turn: float = 0.0):
        from armageddon import default_arm

        self.speed, self.eps, self.turn = float(speed), float(eps), float(turn)
        self.chain = default_arm()
        self.model = mujoco.MjModel.from_xml_string(scene_xml(self.task, self._half()))
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.n = self.chain.dof
        self.substeps = round(DT / self.model.opt.timestep)
        self.max_steps = int(self.episode_seconds / DT)
        self.ee_site = self.model.site("ee").id
        self.finger_q = [self.model.joint(f"finger_{s}").qposadr[0] for s in ("l", "r")]
        self.z_min = 0.012
        self._renderer = None

    def _half(self) -> float:
        return 0.02

    def _home(self):
        from armageddon import HOME, solve

        start = np.array([0.32 + self.rng.uniform(-0.03, 0.03), self.rng.uniform(-0.05, 0.05), 0.22])
        self.p_des, self.yaw_des = start, 0.0
        res = solve(self.chain, start, gripper_down(0.0), q0=HOME.copy(), restarts=10, q_rest=HOME.copy(),
                    nullspace_gain=0.05, rng=np.random.default_rng(0))
        self.q_des = res.q
        self.data.qpos[: self.n] = self.q_des
        self.grip = -1.0
        self.data.qpos[self.finger_q] = OPEN
        self.data.ctrl[: self.n] = self.q_des
        self.data.ctrl[self.n:self.n + 2] = OPEN

    def reset(self, seed: int | None = None) -> dict:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # Surprises get their own stream with a fixed number of draws per step, so the same seed gives
        # the same surprise schedule whatever the policy does (episodes stay paired across methods).
        self.srng = np.random.default_rng([int(self.rng.integers(2**31)), 7])
        mujoco.mj_resetData(self.model, self.data)
        self._home()
        self._spawn()
        mujoco.mj_forward(self.model, self.data)
        self.steps, self.hold, self.glitched = 0, 0, False
        return self.obs()

    def step(self, action) -> tuple[dict, bool, dict]:
        from armageddon import solve

        a = np.clip(np.asarray(action, float), -1, 1)
        lo = np.array([0.15, -0.35, self.z_min])
        hi = np.array([0.62, 0.35, 0.35])
        self.p_des = np.clip(self.p_des + a[:3] * MAX_V * DT, lo, hi)
        self.yaw_des = float(np.clip(self.yaw_des + a[3] * MAX_W * DT, -2.6, 2.6))
        self.q_des = solve(self.chain, self.p_des, gripper_down(self.yaw_des), q0=self.q_des, max_iters=20).q
        self.grip = float(a[4])
        self.data.ctrl[: self.n] = self.q_des
        self.data.ctrl[self.n:self.n + 2] = 0.0 if self.grip > 0 else OPEN
        for _ in range(self.substeps):
            self.data.qfrc_applied[: self.n] = self.data.qfrc_bias[: self.n]
            self._substep()
            mujoco.mj_step(self.model, self.data)
        u, x = self.srng.random(2)
        if u < self.turn * DT:
            self._surprise(float(x))
        self._advance()
        self.steps += 1
        self.hold = self.hold + 1 if self._goal_now() else 0
        success = self.hold >= self.hold_needed
        lost = self._lost()
        timeout = self.steps >= self.max_steps
        done = success or lost or timeout
        self.glitched = self.glitched or self._glitch()
        return self.obs(), done, {"success": success, "lost": lost, "timeout": timeout and not success,
                                  "glitch": self.glitched}

    def _substep(self):
        pass

    def _advance(self):
        pass

    def _surprise(self, x: float):
        pass

    def _glitch(self) -> bool:
        """Physics that should not happen (an object shot out or pushed through the floor)."""
        return False

    def ee(self):
        ee = self.data.site_xpos[self.ee_site].copy()
        R = self.data.site_xmat[self.ee_site].reshape(3, 3)
        return ee, float(np.arctan2(-R[0, 1], R[1, 1]))

    def opening(self) -> float:
        return float(np.mean(self.data.qpos[self.finger_q]) / OPEN)

    def state(self) -> np.ndarray:
        s = np.zeros(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        mujoco.mj_getState(self.model, self.data, s, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        return s

    def render(self, camera="front", width=320, height=240) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height, width)
        self._renderer.update_scene(self.data, camera)
        return self._renderer.render().copy()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class ConveyorEnv(LagEnv):
    task = "conveyor"
    episode_seconds = 8.0
    hold_needed = 10
    BELT_K, BELT_MU = 30.0, 1.0

    def _half(self) -> float:
        return OPEN - self.eps

    def __init__(self, speed=0.1, eps=0.02, seed=0, turn=0.0):
        super().__init__(speed, eps, seed, turn)
        self.half = self._half()
        self.cube_body = self.model.body("cube").id
        self.cube_jnt = self.model.joint(self.model.body("cube").jntadr[0])
        self.mass = float(self.model.body_mass[self.cube_body])

    def _spawn(self):
        self.dir = float(self.rng.choice([-1.0, 1.0]))
        x = self.rng.uniform(0.34, 0.46)
        # Cross the middle about one second in, whatever the speed: speed changes tracking, not reach.
        y = -self.dir * self.speed * self.rng.uniform(0.9, 1.1) + self.rng.uniform(-0.04, 0.04)
        yaw = self.rng.uniform(-np.pi / 4, np.pi / 4)
        q, v = self.cube_jnt.qposadr[0], self.cube_jnt.dofadr[0]
        self.data.qpos[q:q + 7] = [x, y, self.half, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.data.qvel[v:v + 6] = [0, self.dir * self.speed, 0, 0, 0, 0]
        self.belt = np.array([0.0, self.dir * self.speed])

    def _surprise(self, x: float):
        # The belt changes speed: a new value in [0.25, 1.75] x v, same direction (mean speed stays v).
        self.belt = np.array([0.0, self.dir * self.speed * (0.25 + 1.5 * x)])

    def _substep(self):
        v = self.cube_jnt.dofadr[0]
        f = np.zeros(6)
        if self.data.qpos[self.cube_jnt.qposadr[0] + 2] < self.half + 0.004:  # resting on the belt
            dv = self.belt - self.data.qvel[v:v + 2]
            fmax = self.BELT_MU * self.mass * 9.81
            f[:2] = np.clip(self.BELT_K * self.mass * dv, -fmax, fmax)
            # The belt also keeps it from spinning. The cube's yaw inertia is ~1e-5 kg m^2, so the gain must
            # stay small: 2e-4 N m s gives a ~0.07 s time constant, stable at the 2 ms physics step.
            f[5] = -2e-4 * self.data.qvel[v + 5]
        self.data.xfrc_applied[self.cube_body] = f

    def cube(self):
        q, v = self.cube_jnt.qposadr[0], self.cube_jnt.dofadr[0]
        pos = self.data.qpos[q:q + 3].copy()
        w, x, y, z = self.data.qpos[q + 3:q + 7]
        yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        return pos, yaw, self.data.qvel[v:v + 3].copy()

    def _goal_now(self) -> bool:
        pos, _, _ = self.cube()
        ee, _ = self.ee()
        return pos[2] > self.half + LIFT and np.linalg.norm(pos - ee) < 0.05 and self.grip > 0

    def _glitch(self) -> bool:
        pos, _, vel = self.cube()
        return bool(np.abs(vel[:3]).max() > 2.0 or pos[2] < self.half - 0.005)

    def _lost(self) -> bool:
        pos, _, _ = self.cube()
        return abs(pos[1]) > 0.34 or pos[0] > 0.62 or pos[0] < 0.15

    def obs(self) -> dict:
        ee, ee_yaw = self.ee()
        pos, yaw, vel = self.cube()
        o = {"ee_pos": ee, "ee_yaw": np.array([np.sin(ee_yaw), np.cos(ee_yaw)]),
             "gripper": np.array([self.opening()]),
             "obj_pos": pos, "obj_yaw": np.array([np.sin(4 * yaw), np.cos(4 * yaw)]),
             "obj_vel": vel[:2], "obj_rel": pos - ee, "size": np.array([self.half / OPEN])}
        return {k: np.asarray(v, np.float32) for k, v in o.items()}


class TagEnv(LagEnv):
    task = "tag"
    episode_seconds = 6.0
    hold_needed = 1

    def __init__(self, speed=0.1, eps=0.02, seed=0, turn=0.0):
        super().__init__(speed, eps, seed, turn)
        self.target_id = self.model.body("target").mocapid[0]

    def _spawn(self):
        self.t_pos = self.rng.uniform(*TAG_BOX)
        th = self.rng.uniform(-np.pi, np.pi)
        self.t_vel = self.speed * np.array([np.cos(th), np.sin(th)])
        self.data.mocap_pos[self.target_id] = [*self.t_pos, 0.001]

    def _surprise(self, x: float):
        th = 2 * np.pi * x - np.pi  # the disc turns to a new random heading
        self.t_vel = self.speed * np.array([np.cos(th), np.sin(th)])

    def _advance(self):
        self.t_pos = self.t_pos + self.t_vel * DT
        for i in range(2):  # bounce off the box walls
            if self.t_pos[i] < TAG_BOX[0, i] or self.t_pos[i] > TAG_BOX[1, i]:
                self.t_vel[i] *= -1
                self.t_pos[i] = np.clip(self.t_pos[i], TAG_BOX[0, i], TAG_BOX[1, i])
        self.data.mocap_pos[self.target_id] = [*self.t_pos, 0.001]

    def _goal_now(self) -> bool:
        ee, _ = self.ee()
        return np.linalg.norm(ee[:2] - self.t_pos) < self.eps and ee[2] < 0.03

    def _lost(self) -> bool:
        return False

    def obs(self) -> dict:
        ee, ee_yaw = self.ee()
        pos = np.array([*self.t_pos, 0.0])
        o = {"ee_pos": ee, "ee_yaw": np.array([np.sin(ee_yaw), np.cos(ee_yaw)]),
             "gripper": np.array([self.opening()]),
             "obj_pos": pos, "obj_yaw": np.zeros(2), "obj_vel": self.t_vel.copy(),
             "obj_rel": pos - ee, "size": np.array([self.eps / OPEN])}
        return {k: np.asarray(v, np.float32) for k, v in o.items()}


ENVS = {"conveyor": ConveyorEnv, "tag": TagEnv}
OBS_KEYS = ("ee_pos", "ee_yaw", "gripper", "obj_pos", "obj_yaw", "obj_vel", "obj_rel", "size")


def make(task: str, speed: float, eps: float, seed: int = 0, turn: float = 0.0) -> LagEnv:
    """turn: rate (per second) of surprises, i.e. random changes of the target's motion."""
    return ENVS[task](speed=speed, eps=eps, seed=seed, turn=turn)


def flat(obs: dict, keys=OBS_KEYS) -> np.ndarray:
    return np.concatenate([np.asarray(obs[k], np.float32).ravel() for k in keys])


# ---------------------------------------------------------------- experts --

def _v(err, gain=8.0):
    return np.clip(gain * np.asarray(err), -MAX_V, MAX_V) / MAX_V


class ConveyorExpert:
    """Memoryless: the action is a smooth function of the current observation (no phase counter),
    which is what made SPUD's pick expert clonable. It leads the moving cube with velocity feed-forward."""

    lead = 0.0

    def reset(self):
        pass

    def act(self, o) -> np.ndarray:
        ee, cube, vel = o["ee_pos"], o["obj_pos"], o["obj_vel"]
        half = float(o["size"][0]) * OPEN
        squeeze = half / OPEN  # normalised opening when the pads touch the cube
        opening = float(o["gripper"][0])
        near = np.linalg.norm(cube - ee) < 0.035
        a = np.zeros(5)
        ff = vel / MAX_V

        if near and opening < 0.92:  # closing on it or holding it
            a[4] = 1.0
            a[:2] = np.clip(ff + _v(cube[:2] - ee[:2], 4.0) * 0.5, -1, 1)
            if opening > squeeze + 0.08:  # pads not on the cube yet: keep tracking, don't lift
                return a
            a[2] = _v(half + LIFT + 0.05 - ee[2], 8.0)
            return a

        if opening < squeeze - 0.12:  # closed on air: open and back off upward
            a[4] = -1.0
            a[2] = _v(0.10 - ee[2], 5.0)
            a[:2] = ff
            return a

        ee_yaw = float(np.arctan2(o["ee_yaw"][0], o["ee_yaw"][1]))
        cube_yaw = float(np.arctan2(o["obj_yaw"][0], o["obj_yaw"][1])) / 4
        options = cube_yaw + np.pi / 2 * np.arange(-3, 4)
        dyaw = float(options[np.argmin(np.abs(options - ee_yaw))] - ee_yaw)
        aim = cube[:2] + vel * self.lead
        xy_err = aim - ee[:2]
        s = (np.clip(1 - (np.linalg.norm(xy_err) - 0.004) / 0.02, 0, 1)
             * np.clip(1 - (abs(dyaw) - 0.03) / 0.25, 0, 1))
        grasp_z = cube[2] - 0.004
        z_t = 0.10 * (1 - s) + grasp_z * s
        a[:2] = np.clip(ff + _v(xy_err, 8.0), -1, 1)
        a[2] = _v(z_t - ee[2], 8.0)
        a[3] = np.clip(4.0 * dyaw, -MAX_W, MAX_W) / MAX_W
        a[4] = 1.0 if (np.linalg.norm(cube[:2] - ee[:2]) < 0.008 and ee[2] - grasp_z < 0.008) else -1.0
        return a


class TagExpert:
    lead = 0.0

    def reset(self):
        pass

    def act(self, o) -> np.ndarray:
        ee, t, vel = o["ee_pos"], o["obj_pos"], o["obj_vel"]
        eps = float(o["size"][0]) * OPEN
        aim = t[:2] + vel * self.lead
        err = aim - ee[:2]
        s = np.clip(1 - (np.linalg.norm(err) - 0.25 * eps) / 0.03, 0, 1)
        z_t = 0.10 * (1 - s) + 0.015 * s
        a = np.zeros(5)
        a[:2] = np.clip(vel / MAX_V + _v(err, 8.0), -1, 1)
        a[2] = _v(z_t - ee[2], 8.0)
        a[4] = -1.0
        return a


EXPERTS = {"conveyor": ConveyorExpert, "tag": TagExpert}
