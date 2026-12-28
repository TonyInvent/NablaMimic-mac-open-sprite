"""XSoma full-body numerical guard. No drive access or command transport."""
import ctypes as ct
import numpy as np
from bridge import HERE, require


class XSomaCheck:
    def __init__(self, cfg):
        self.cfg = cfg
        self.failed = False
        self.calls = 0
        lib = self.lib = ct.CDLL(str(HERE/"build/xsoma_check.so"))
        addr = ct.c_void_p
        lib.pd_open.argtypes = [ct.c_char_p,addr,addr]
        lib.pd_open.restype = addr
        lib.pd_close.argtypes = [addr]
        lib.pd_close.restype = None
        lib.pd_error.restype = ct.c_char_p
        lib.pd_check.argtypes = [addr,addr,addr,addr]
        lib.pd_check.restype = ct.c_int
        kp,kd = (np.ascontiguousarray(cfg.drive[k],dtype=np.float64) for k in ("kp","kd"))
        require(kp.shape==kd.shape==(31,), "Invalid full-body gains")
        self.handle = lib.pd_open(bytes(HERE/"hardware"),kp.ctypes.data,kd.ctypes.data)
        if not self.handle:
            raise RuntimeError(lib.pd_error().decode())

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.lib.pd_close(self.handle)
        self.handle = None

    def simulation_step(self, sensor, bounded, jac=None):
        """Return the signed post-quantization joint effort for a physics step."""
        metrics = self.check(sensor, bounded)
        torque = np.empty(31, dtype=np.float64)
        read = self.lib.pd_simulated_torque
        read.argtypes = [ct.c_void_p, ct.c_void_p]
        read.restype = ct.c_int
        require(read(self.handle, torque.ctypes.data) == 0 and
                np.array_equal(abs(torque), metrics[1]), "Decoded effort mismatch")
        if jac is None:
            jac = self.cfg.kin.jacobian(self.cfg.kin.joints(sensor[:31]))
        return jac.T @ torque, metrics

    def check(self, sensor, bounded):
        require(self.handle and not self.failed, "Motor check closed or latched")
        self.failed = True
        sensor = np.ascontiguousarray(sensor,dtype=np.float64)
        target = np.ascontiguousarray(bounded,dtype=np.float64)
        require(sensor.shape==(69,) and np.isfinite(sensor).all(),"Bad PD sensor")
        self.cfg.check_preview(target, sensor[:31])
        result = np.empty((6,31),dtype=np.float64)
        if self.lib.pd_check(self.handle,sensor.ctypes.data,target.ctypes.data,result.ctypes.data):
            raise RuntimeError(self.lib.pd_error().decode())
        require(np.isfinite(result).all() and result[0].min()>0 and
                np.all(result[1]<=result[2]+1e-9), "Unsafe encoded estimate")
        self.calls += 1
        self.failed = False
        return result
