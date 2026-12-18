"""Export EMA weights and test deterministic, free-base CPU MuJoCo rollouts."""
import argparse
from pathlib import Path
import json
import hashlib

import jax
import numpy as np
import mujoco
from nablapo.config import resolve
from nablapo.core import checkpoint
from nablapo.core.trainer import actor_spec_for
from nablapo.nets import actor
from nablapo.policy.spec import flat_params
from nablapo.policy.load import load

from .task import SpriteTask
from .assets import scene, BANKS, robot


def export(run, out, template, update):
    arrays, meta = checkpoint.read(run/"ckpt"/f"actor_{update:06d}.npz")
    params = checkpoint.restore(arrays, "actor", template)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out/"actor.npz", **flat_params(params))
    spec = json.loads((run/"policy_spec.json").read_text())
    spec["provenance"].update(meta, weights_sha256=hashlib.sha256((out/"actor.npz").read_bytes()).hexdigest())
    (out/"policy_spec.json").write_text(json.dumps(spec, indent=2)+"\n")
    return load(out)


def evaluator(env):
    m = scene.build_model(visual=False)
    reset = jax.jit(env.reset)
    observe = jax.jit(lambda s: env.policy_obs(s, None))
    refs = np.asarray(env.ref_qpos)

    @jax.jit
    def finish(s, a, q, v):
        new = env.finish_physics(s, a, q, v, s.dx.qacc_warmstart)
        return new, env.reward(s, new, a)[0], env.terminated(new)

    def evaluate(pi, out):
        summary, poses = [], {}
        for name, start, length in zip(env.lib_names, env.starts, env.lengths):
            state = reset(jax.random.PRNGKey(0), start)
            d = mujoco.MjData(m)
            d.qpos[:], d.qvel[:] = state.dx.qpos, state.dx.qvel
            qs, score = [d.qpos.copy()], 0.
            for f in range(start+1, start+length):
                act = pi.act(*observe(state))
                d.ctrl[:] = pi.targets(act, refs[f,7:])
                mujoco.mj_step(m, d, nstep=robot.DECIMATION)
                if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                    raise FloatingPointError(name)
                state, reward, done = finish(state, act, d.qpos.astype('f'), d.qvel.astype('f'))
                qs.append(d.qpos.copy())
                score += float(reward)
                if done:
                    break
            poses[name] = np.array(qs)
            delta = poses[name][1:] - refs[start+1:start+len(qs)]
            summary.append(dict(clip=name, completed=not bool(done), steps=len(qs)-1, total=int(length)-1,
                                normalized_return=float(score/((length-1)*env.max_reward)),
                                joint_mae_deg=float(np.rad2deg(abs(delta[:,7:]).mean())),
                                pelvis_final_error_m=float(np.linalg.norm(delta[-1,:3]))))
        metrics = dict(completed=sum(x['completed'] for x in summary),
                       mean_return=float(np.mean([x["normalized_return"] for x in summary])), clips=summary)
        np.savez_compressed(out/"rollouts.npz", **poses)
        (out/"evaluation.json").write_text(json.dumps(metrics, indent=2)+"\n")
        print(out, metrics, flush=True)
    return evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("updates", nargs="+", type=int)
    args = ap.parse_args()
    run = args.run
    cfg = resolve(run/"config.resolved.toml").config
    expected = json.loads((run/"run.jsonl").read_text().splitlines()[0])["task"]["data_sha256"]
    if expected != hashlib.sha256(BANKS[cfg.task.data_dir].read_bytes()).hexdigest():
        raise ValueError("Motion bank differs from training")
    env = SpriteTask(cfg.task).make_env(eval_mode=True)
    template = actor.init(jax.random.PRNGKey(0), actor_spec_for(env, cfg))
    evaluate = evaluator(env)
    for update in args.updates:
        out = run/f"eval_{update:06d}"
        evaluate(export(run, out, template, update), out)


if __name__ == "__main__":
    main()
