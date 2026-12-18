from dataclasses import replace

import jax
import numpy as np
from nablapo.config import resolve

from sprite.task import SpriteTask


def test_nine_g1_inherits_upstream_recipe():
    g1 = resolve("configs/lafan1_tracking.toml").config
    nine = resolve("configs/nine_g1.toml").config
    assert nine == replace(
        g1,
        task=replace(g1.task, engine="forest", data_dir="nine"),
        learner=replace(g1.learner, window=replace(g1.learner.window, remat=True)),
        run=replace(g1.run, updates=2000, log_every=1, ckpt_every=10, full_ckpt_every=20),
    )


def test_kinematics_and_layout():
    cfg = resolve("configs/opensprite.toml", ['task.data_dir="nine"']).config
    env = SpriteTask(cfg.task).make_env(eval_mode=True)
    frames = np.concatenate([env.starts, env.starts+10, env.starts+env.lengths//2])
    states = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), len(frames)), frames)
    ids = env.body_ids
    for name, computed, ref in [
        ("position", states.dx.xpos, env.ref_body_pos),
        ("orientation", states.dx.xquat, env.ref_body_quat),
        ("velocity", states.dx.lin, env.ref_body_lin),
        ("angular velocity", states.dx.ang, env.ref_body_ang),
    ]:
        error = abs(computed[:,ids]-ref[frames]).max()
        print(name, float(error))
        assert error < 1e-4
    s = jax.tree.map(lambda x: x[0], states)
    assert s.hist.size == env.obs.hist_dim == 990
    assert env.goal(s).size == env.obs.goal_dim == 726
    assert env.critic_obs(s).size == env.obs.critic_dim
    assert np.isclose(env.reward(s, s, s.prev_a)[1]["body_ori"], .02)
    np.testing.assert_allclose(env.ctrl_of(s.prev_a, s.index), env.ref_qpos[1,7:])


def test_reference_boundaries():
    cfg = resolve("configs/nine.toml").config
    env = SpriteTask(cfg.task).make_env(eval_mode=True)
    for frame in env.starts + env.lengths - 1:
        np.testing.assert_array_equal(env.action_base(frame), env.ref_qpos[frame, 7:])
        np.testing.assert_array_equal(env.goal_ref(frame), np.tile(env.goal_feat[frame], 10))


def test_lafan40_inherits_upstream_recipe():
    base = resolve("configs/lafan1_tracking.toml").config
    cfg = resolve("configs/opensprite_lafan40.toml").config
    assert cfg == replace(
        base,
        task=replace(base.task, engine="forest", data_dir="lafan40"),
        learner=replace(base.learner, window=replace(base.learner.window, remat=True)),
        run=replace(base.run, updates=2000, log_every=1, ckpt_every=10, full_ckpt_every=20),
    )


def test_lafan40_preview_and_rollout_metrics():
    import csv
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent
    results = root / "results/lafan40"
    index = json.loads((results / "excerpts.json").read_text())
    reports = json.loads((results / "replay.json").read_text())
    names = {Path(row.split()[1]).stem for row in (root / "scripts/lafan1_g1.sha256").read_text().splitlines()
             if row and not row.startswith("#")}
    by_name = {row["clip"]: row for row in reports}
    assert index["update"] == 1500 and index["fps"] == 50
    assert len(reports) == len(index["clips"]) == len(names) == 40
    assert set(by_name) == {row["clip"] for row in index["clips"]} == names
    assert sum(r["steps"] for r in reports) == 441080
    offset = 0
    for shot in index["clips"]:
        row = by_name[shot["clip"]]
        assert row["completed"] and row["steps"] == row["total"]
        assert shot["offset"] == offset and 0 <= shot["start"] < shot["start"] + shot["n"] <= row["steps"] + 1
        offset += shot["n"]
    assert offset == 194 * index["fps"]
    with (results / "comparison.csv").open() as f:
        replay = [r for r in csv.DictReader(f) if r["policy"] == "ONNX" and int(r["update"]) == index["update"]]
    assert len(replay) == 40 and {r["clip"] for r in replay} == names
    for item in replay:
        assert int(item["steps"]) == by_name[item["clip"]]["steps"]
        assert item["completed"] == "True"
