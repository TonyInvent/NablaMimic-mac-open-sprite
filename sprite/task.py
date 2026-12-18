"""OpenSprite tracking environment for NablaPO 0.1.0."""
import hashlib
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import mujoco
from mujoco.mjx._src import math as mjm
from nablapo.tasks.api import Built, ObsLayout, SamplerSpace, Segment
from nablapo.tasks.tracking.env import TrackingEnv, TRACK_TERMS, HIST, FUTURE, NOISE, SCALE
from nablapo.tasks.tracking.motion import MotionLibrary
from nablapo.tasks.tracking.task import TrackingTask

from .assets import BANKS, clips, engine, robot
from .metal import Metal


def library(m, bank):
    names, poses, velocities = [], [], []
    for name, (p, r, j, _) in clips(bank):
        q = np.c_[p, r, j].astype(float)
        v = np.empty((len(q), m.nv))
        for i in range(len(q)):
            a, b = max(i-1, 0), min(i+1, len(q)-1)
            mujoco.mj_differentiatePos(m, v[i], (b-a)/50, q[a], q[b])
        names.append(name)
        poses.append(q)
        velocities.append(v)
    lengths = np.array(list(map(len, poses)), np.int32)
    ends = lengths.cumsum(dtype=np.int32)
    q, v = np.concatenate(poses), np.concatenate(velocities)
    d = mujoco.MjData(m)
    ids = [m.body("robot/" + n).id for n in robot.TRACKED_BODIES]
    fields = tuple(np.empty((len(q), len(ids), width), np.float32) for width in (3,4,3,3))
    for i, (pose, vel) in enumerate(zip(q, v)):
        d.qpos[:], d.qvel[:] = pose, vel
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        ang = d.cvel[ids, :3]
        lin = d.cvel[ids, 3:] + np.cross(ang, d.xpos[ids] - d.subtree_com[1])
        fields[0][i], fields[1][i], fields[2][i], fields[3][i] = d.xpos[ids], d.xquat[ids], lin, ang
    return MotionLibrary(q.astype('f'), v.astype('f'), *fields,
                         np.repeat(ends-1, lengths), names, ends-lengths, 50.,
                         robot.TRACKED_BODIES, {bank.name: hashlib.sha256(bank.read_bytes()).hexdigest()})


class Data(NamedTuple):
    qpos: jax.Array
    qvel: jax.Array
    qacc_warmstart: jax.Array
    xpos: jax.Array
    xquat: jax.Array
    lin: jax.Array
    ang: jax.Array

    @property
    def qacc(self):
        return self.qacc_warmstart

    def replace(self, **kwargs):
        return self._replace(**kwargs)


class SpriteEnv(TrackingEnv):
    def __init__(self, m, lib, cfg):
        if cfg.physics != "engine" or cfg.engine != "forest" or cfg.engine_normal != 3 or cfg.engine_clamp_kv:
            raise ValueError("The Metal adapter uses forest with normal=3 and clamp_kv=0")
        self.m, self.cfg, self.dt = m, cfg, .02
        self.nu = self.action_dim = m.nu
        self.kp, self.effort = m.actuator_gainprm[:, 0], m.actuator_forcerange[:, 1]
        self._q0_np = robot.default_joint_pos()
        self.q0 = jnp.asarray(self._q0_np, jnp.float32)
        self.action_scale = jnp.asarray(robot.action_scales(), jnp.float32)
        self.action_origin = jnp.zeros(m.nu)
        self.ctrl_lo, self.ctrl_hi = (jnp.full(m.nu, x) for x in (-jnp.inf, jnp.inf))
        jr = m.jnt_range[1:]
        mid, half = jr.mean(1), .45 * (jr[:, 1] - jr[:, 0])
        self.soft_lo, self.soft_hi = jnp.array(mid-half), jnp.array(mid+half)
        self.body_ids = jnp.array([m.body("robot/" + n).id for n in lib.bodies])
        self.anchor_k = lib.bodies.index(robot.COM_BODY)
        self.torso_id = int(self.body_ids[self.anchor_k])
        self.weights = {k: getattr(cfg.reward, k) for k in (*TRACK_TERMS, "action_rate", "joint_limit")}
        self.max_reward = self.dt * sum(self.weights[k] for k in TRACK_TERMS)
        self.hazard_thresholds = cfg.term_height, cfg.term_tilt
        if (not cfg.residual_action or cfg.ref_vel_point != "origin" or m.actuator_ctrllimited.any()
                or m.nbody != 33 or m.jnt_pos.any() or not np.array_equal(m.jnt_bodyid, np.arange(1,33))):
            raise ValueError("Expected the OpenSprite v5 free base, hinge order and residual servo configuration")
        self.d0 = Data(*[jnp.zeros(n) for n in (38, 37, 37, (33,3), (33,4), (33,3), (33,3))])
        self.set_library(lib)
        self.xi_dim = 4+m.nu
        self.hist_dim, self.goal_dim = HIST*99, FUTURE*72+6
        self.critic_dim = 99+self.goal_dim+13+self.xi_dim
        hist = tuple(Segment(k, n, SCALE.get(k, 1.), NOISE.get(k, 0.)) for k, n in (
            ("joint_pos",31), ("joint_vel",31), ("ang_vel",3), ("gravity",3), ("prev_action",31)))
        goal = (Segment("ref_frames", FUTURE*72), Segment("anchor_ori", 6, 1., .05))
        self.obs = ObsLayout(hist, HIST, goal, 6 if cfg.anchor_to_decoder else 0,
                             (Segment("critic", self.critic_dim),))

    def origin_lin_table(self, qpos, qvel):
        return self.ref_body_lin  # computed at the body origin by library()

    def _noise(self, key):
        scale = jnp.array([s.noise*s.scale for s in self.obs.history for _ in range(s.dim)])
        return jax.random.uniform(key, scale.shape, minval=-1., maxval=1.) * scale

    def model_for(self, xi):
        # Body origins do not depend on mass offsets. Metal gets xi separately.
        return self.m

    def _body_vel(self, dx):
        return dx.lin[self.body_ids], dx.ang[self.body_ids]

    def _post(self, m, dx):
        # Compose relative transforms and twists by doubling the ancestor
        # distance at each stage. Body 0 is the identity transform.
        q, v = dx.qpos, dx.qvel
        rot, mul = jax.vmap(mjm.rotate), jax.vmap(mjm.quat_mul)
        axes = jnp.array(m.jnt_axis[1:])
        local = jax.vmap(mjm.axis_angle_to_quat)(axes, q[7:])
        r = jnp.concatenate((jnp.array([[1.,0.,0.,0.]]), q[None,3:7],
                             mul(jnp.array(m.body_quat[2:]), local)))
        p = jnp.array(m.body_pos).at[1].set(q[:3])
        w = rot(jnp.concatenate((jnp.zeros((1,3)), v[None,3:6], axes*v[6:,None])), r)
        u = jnp.zeros_like(p).at[1].set(v[:3])
        parent = m.body_parentid.copy()
        while parent.any():
            off = rot(p, r[parent])
            u = u[parent] + rot(u, r[parent]) + jnp.cross(w[parent], off)
            w = w[parent] + rot(w, r[parent])
            p, r = p[parent] + off, mul(r[parent], r)
            parent = parent[parent]
        return dx.replace(xpos=p, xquat=r, ang=w, lin=u)


class SpriteTask(TrackingTask):
    name = "opensprite"

    def make_env(self, lib=None, eval_mode=False):
        m = engine.model()
        env = SpriteEnv(m, lib or library(m, BANKS[self.cfg.data_dir]), self.cfg)
        return self.eval_env(env) if eval_mode else env

    def build(self, ctx):
        env = self.make_env()
        sizes = tuple(sorted(set(ctx["batch_sizes"])))
        m = env.m
        env.physics = {n: Metal(m, n, self.cfg.solver_iterations) for n in sizes}
        space = SamplerSpace("library", env.n_frames, clip_starts=env.starts, clip_lengths=env.lengths,
                             bin_size=round(self.cfg.bin_seconds/env.dt), valid=env.valid)
        return Built(env, space, dict(physics=dict(backend="NablaEngine Metal forest"),
                                      clips=len(env.starts), frames=env.n_frames,
                                      data_sha256=hashlib.sha256(BANKS[self.cfg.data_dir].read_bytes()).hexdigest()), sizes)

    def policy_spec(self, env):
        spec = super().policy_spec(env)
        spec["robot"].update(model="OpenSprite v5", joint_names=list(robot.JOINT_NAMES))
        del spec["control"]["control_range"]
        return spec
