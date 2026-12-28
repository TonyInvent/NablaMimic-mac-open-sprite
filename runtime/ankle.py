"""Batch access to the same two ankle maps used in the native inner loop."""
import ctypes as ct
from pathlib import Path

import numpy as np


class Kinematics:
    def __init__(self, cfg):
        self.cfg = cfg
        self.blocks = []
        for side, j, m in [("left", 4, 4), ("right", 10, 12)]:
            if (cfg.joints[j:j+2] != [f"{side}_ankle_{a}_joint" for a in ("pitch", "roll")]
                    or cfg.motors[m:m+2] != [f"{side}_ankle_motor_{a}" for a in ("a", "b")]):
                raise ValueError("Ankle ordering mismatch")
            self.blocks.append((slice(j, j+2), slice(m, m+2)))
        lib = ct.CDLL(str(Path(__file__).resolve().parent / "build/xsoma_check.so"))
        self.geometry = bool(lib.ankle_geometry_enabled())
        self.convert_error = lib.pd_error
        self.convert_error.restype = ct.c_char_p
        self.convert = lib.ankle_map
        self.convert.argtypes = [ct.c_int, ct.c_size_t, ct.c_void_p, ct.c_void_p]
        self.convert.restype = ct.c_int

    def _map(self, x, inverse):
        x = np.ascontiguousarray(x, dtype=np.float64)
        if x.ndim < 1 or x.shape[-1] != 31:
            raise ValueError("Expected 31 coordinates")
        out = np.empty(x.shape[:-1] + (2, 6))
        if self.convert(inverse, x.size//31, x.ctypes.data, out.ctypes.data):
            raise ValueError(self.convert_error().decode())
        return x, out

    def _state(self, x, v, inverse):
        x, blocks = self._map(x, inverse)
        cfg = self.cfg
        mat = cfg.inverse if inverse else cfg.forward
        pos = (x-cfg.zero) @ mat.T if inverse else x @ mat.T + cfg.zero
        if v is not None:
            v = np.asarray(v, dtype=float)
            if v.shape != x.shape:
                raise ValueError("Position and velocity dimensions differ")
            vel = v @ mat.T
        for side, (j, m) in enumerate(self.blocks):
            src, dst = (m, j) if inverse else (j, m)
            block = blocks[..., side, :]
            pos[..., dst] = block[..., :2]
            if v is not None:
                jac = block[..., 2:].reshape(x.shape[:-1] + (2, 2))
                vel[..., dst] = np.einsum("...ij,...j->...i", jac, v[..., src])
        return pos if v is None else (pos, vel)

    def joints(self, m, dm=None):
        return self._state(m, dm, True)

    def motors(self, q, dq=None):
        return self._state(q, dq, False)

    def jacobian(self, x, *, inverse=False):
        """Return dm/dq at q, or dq/dm at m when inverse=True."""
        x, blocks = self._map(x, inverse)
        mat = self.cfg.inverse if inverse else self.cfg.forward
        result = np.broadcast_to(mat, x.shape[:-1] + (31, 31)).copy()
        for side, (j, m) in enumerate(self.blocks):
            src, dst = (m, j) if inverse else (j, m)
            result[..., dst, src] = blocks[..., side, 2:].reshape(x.shape[:-1] + (2, 2))
        return result
