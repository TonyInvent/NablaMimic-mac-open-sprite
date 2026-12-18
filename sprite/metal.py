"""Batched JAX reverse-mode interface to NablaEngine's Metal forest."""
from threading import Lock
from unittest.mock import patch

import jax
import numpy as np

from .assets import engine


def build_engine(model, worlds):
    # The XSoma generator hard-codes a 32-contact budget. Full-body falls can
    # exceed it. Override only generation, keeping the runtime's strict checks.
    generate = engine.metal_source

    def full_body_source(*args, **options):
        options.update(max_contacts=64, max_rows=320)
        return generate(*args, **options)

    with patch.object(engine, "metal_source", full_body_source):
        simulator = engine.build(model, worlds)
    if simulator.maxcon < 64 or simulator.nefc < 320 or not simulator.strict:
        raise RuntimeError("Unexpected Metal contact budget or disabled overflow checks")
    return simulator


def specs(*xs):
    return tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in xs)


class Metal:
    def __init__(self, model, worlds, iterations):
        self.e = build_engine(model, worlds)
        self.iterations = iterations
        self.lock = Lock()

        @jax.custom_vjp
        def step(q, v, warm, u, mu, com):
            return jax.pure_callback(self.advance, specs(q, v, warm), q, v, warm, u, mu, com)

        def forward(*args):
            return step(*args), args

        def backward(args, cot):
            q, v, _, u, _, _ = args
            dq, dv, du = jax.pure_callback(self.reverse, specs(q, v, u), *args, *cot[:2])
            return dq, dv, None, du, None, None

        step.defvjp(forward, backward)
        self.step = step

    def _run(self, q, v, warm, u, mu, com, *, tape):
        e = self.e
        s = e.state(0)
        s["qpos"][:], s["qvel"][:], s["warm"][:] = q, v, warm
        s["bam"][:] = 0
        e.ctrl[0], e.fric[:], e.com[:] = u, mu, com
        e.forward(iterations=self.iterations, tape=tape)

    def advance(self, *args):
        with self.lock:
            self._run(*args, tape=False)
            return tuple(self.e.state(1)[k].copy() for k in ("qpos", "qvel", "warm"))

    def reverse(self, *args):
        # Recompute the tape to keep memory independent of the number of
        # integration substeps saved by JAX across a training window.
        with self.lock:
            self._run(*args[:-2], tape=True)
            e = self.e
            c = e.cot(1)
            c["gq"][:], c["gv"][:], c["gb"][:] = *args[-2:], 0
            e.adjoint()
            return e.cot(0)["gq"].copy(), e.cot(0)["gv"].copy(), e.gctrl[0, :, :e.nu].copy()
