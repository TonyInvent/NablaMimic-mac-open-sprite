"""Kinematic estimates for shadow evaluation. Cannot verify physical support."""
import numpy as np
import mujoco as mj
from bridge import require
from imu import body_rotation, waist_rotation


class ModelFeedback:
    # Maximum model-estimated foot gap for the stationary check, in metres.
    FOOT_CLEARANCE_M = 0.010

    def __init__(self, cfg):
        from motion_controller.simulation import Scene
        require(mj.__version__=="3.17.0", "Wrong physics version")
        self.cfg=cfg
        self.scene=Scene(cfg.bundle)
        self.m=m=self.scene.m
        require([m.joint(i+1).name for i in range(31)]==["robot/"+j for j in cfg.joints],
                "Unexpected model order")
        self.d=mj.MjData(m)
        self.boxes=m.geom_type==mj.mjtGeom.mjGEOM_BOX
        self.capsules=m.geom_type==mj.mjtGeom.mjGEOM_CAPSULE
        require(np.array_equal(np.flatnonzero(~(self.boxes|self.capsules)),[self.scene.floor]),
                "Unknown shape in scene")
        self.feet=np.array(sorted(self.scene.feet))
        require(self.boxes[self.feet].all(),"Unexpected foot shape")
        self.jac=np.empty((3,m.nv))

    def estimate(self, sensor, initial=False):
        m,d,scene,cfg=self.m,self.d,self.scene,self.cfg
        require(sensor.shape==(69,) and np.isfinite(sensor).all() and
                abs(np.linalg.norm(sensor[-4:])-1)<1e-5, "Invalid pose input")
        q,dq=cfg.kin.joints(sensor[:31],sensor[31:62])
        R=body_rotation(sensor[62:])
        d.qpos[:3]=[0,0,2]
        mj.mju_mat2Quat(d.qpos[3:7],R.ravel())
        d.qpos[7:]=q
        d.qvel[:3]=0
        d.qvel[3:6]=-sensor[62:65][::-1]
        d.qvel[6:]=dq
        mj.mj_fwdPosition(m,d)
        z=d.geom_xmat[:,6:]
        extent=np.where(self.boxes,(abs(z)*m.geom_size).sum(axis=1),
                        m.geom_size[:,0]+abs(z[:,2])*m.geom_size[:,1])
        bottom=d.geom_xpos[:,2]-extent
        bottom[scene.floor]=np.inf
        height=2-float(bottom.min())
        floor_gap=bottom-bottom.min()
        d.qpos[2]=height-1e-7
        mj.mj_fwdPosition(m,d)
        # Infer a base velocity only under a no-slip, double-support hypothesis.
        feet_near=bool((floor_gap[self.feet]<self.FOOT_CLEARANCE_M).all())
        speed=None
        if feet_near:
            velocities=[]
            for g in self.feet:
                point=d.geom_xpos[g]-m.geom_size[g,2]*d.geom_xmat[g].reshape(3,3)[:,2]
                mj.mj_jac(m,d,self.jac,None,point,m.geom_bodyid[g])
                velocities.append(self.jac@d.qvel)
            speed=max(float(np.linalg.norm(v)) for v in velocities)
        state=scene.feedback(d,initial)
        require(np.allclose(state.waist,waist_rotation(R,q),atol=1e-6),"Waist FK mismatch")
        upright=bool(state.upright)
        still=bool(upright and feet_near and speed<.10 and np.linalg.norm(d.qvel[3:6])<.35)
        return dict(supine=bool(state.supine),upright=upright,stationary=still,
                    hip_heel=float(state.hip_heel),hip_elbow=float(state.hip_elbow),
                    height_m=height,foot_speed_m_s=speed,verified_support=False)
