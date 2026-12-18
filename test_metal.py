import jax
import numpy as np
import mujoco
from sprite.assets import BANKS, clips, engine, scene
from sprite.metal import Metal


def test_physics():
    n = 64
    m = engine.model()
    sim = Metal(m, n, 10)
    p, r, j, _ = next(clips(BANKS["funk"]))[1]
    q = np.c_[p, r, j][:n].astype('f')
    q[n//2:, 2] += .2
    v = np.zeros((n, m.nv), 'f')
    u = q[:, 7:] + .015
    mu, com = np.ones(n, 'f'), np.zeros((n, 3), 'f')

    def step(ctrl):
        return sim.step(q, v, v, ctrl, mu, com)[:2]

    (pos, vel), pull = jax.vjp(step, u)
    ref = scene.build_model(visual=False)
    d = mujoco.MjData(ref)
    err = []
    for i in range(n):
        mujoco.mj_resetData(ref, d)
        d.qpos[:], d.ctrl[:] = q[i], u[i]
        mujoco.mj_step(ref, d, nstep=10)
        err.append((abs(d.qpos-pos[i]).max(), abs(d.qvel-vel[i]).max()))
    rng = np.random.default_rng(123)
    direction = rng.normal(size=u.shape).astype('f')
    cot = rng.normal(size=vel.shape).astype('f')
    grad, = pull((np.zeros_like(pos), cot))
    eps = .0002
    v1, v2 = [np.asarray(step(u+s*eps*direction)[1]) for s in (1,-1)]
    fd = np.sum((v1-v2)*cot, axis=1)/(2*eps)
    adj = np.sum(grad*direction, axis=1)
    for group in (slice(None, n//2), slice(n//2, None)):
        rel = np.linalg.norm((fd-adj)[group])/np.linalg.norm(fd[group])
        print('max q, v error', np.max(err[group], axis=0), 'relative VJP error', rel)
        assert rel < .05
    assert np.max(err, axis=0)[0] < .001
    assert np.max(err, axis=0)[1] < .05


if __name__ == '__main__':
    test_physics()
