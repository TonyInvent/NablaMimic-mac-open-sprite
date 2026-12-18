"""Refine complete IK outputs, validate the OpenSprite motion contract, then pack."""
from retarget_lafan40 import (DATA, PARTS, Path, ProcessPoolExecutor, digest, sources,
                              geometry_quality, mj, np, robot_contract, opensprite, json,
                              gaussian_filter1d, refine_angles)
import osqp
from scipy import sparse
from scipy.ndimage import grey_opening
from retarget.processing import strict_float32_angles


def separate(model, poses, limits):
    """Reduce interpenetration while favoring adjustments of the arm joints."""
    data = mj.MjData(model)
    a, b = np.empty((2, 3, model.nv))
    weights = np.array([1. if 'shoulder' in name or 'elbow' in name or 'wrist' in name else .2
                        for name in opensprite.JOINT_NAMES])
    delta = np.zeros_like(poses[:,7:])
    for i, pose in enumerate(poses):
        data.qpos[:] = pose
        for _ in range(12):
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            mj.mj_collision(model, data)
            if not data.ncon:
                break
            worst = min(data.contact, key=lambda c: c.dist)
            if worst.dist > -.0005:
                break
            n, p = worst.frame[:3], worst.pos
            first, second = model.geom_bodyid[worst.geom]
            mj.mj_jac(model, data, a, None, p, first)
            mj.mj_jac(model, data, b, None, p, second)
            gradient = n @ (b-a)[:,6:]
            q = data.qpos[7:]
            g = weights * gradient
            g[((q<=limits[:,0]+1e-5)&(g<0))|((q>=limits[:,1]-1e-5)&(g>0))] = 0
            step = (.002-worst.dist) * g / (g @ gradient + .0001)
            q[:] = np.clip(q+np.clip(step,-.09,.09), *limits.T)
        delta[i] = data.qpos[7:] - pose[7:]
    poses[:,7:] += gaussian_filter1d(delta, .75, axis=0)


def resolve_contacts(m, q, limits, speeds, name):
    """Apply local corrections with a velocity-feasible envelope on both sides."""
    d = mj.MjData(m)
    ja, jb = np.empty((2,3,m.nv))
    speed = speeds * .985 / 50.
    weights = np.array([1. if any(w in s for w in ('shoulder','elbow','wrist')) else .05
                        for s in opensprite.JOINT_NAMES])
    angles = q[:,7:]
    active = range(len(q))
    for iteration in range(10):
        changed = set()
        for i in active:
            d.qpos[:] = q[i]
            mj.mj_kinematics(m,d)
            mj.mj_comPos(m,d)
            mj.mj_collision(m,d)
            if not d.ncon:
                continue
            c = min(d.contact, key=lambda contact: contact.dist)
            if c.dist >= -.002:
                continue
            a,b = m.geom_bodyid[c.geom]
            mj.mj_jac(m,d,ja,None,c.pos,a)
            mj.mj_jac(m,d,jb,None,c.pos,b)
            normal = c.frame[:3] @ (jb-ja)[:,6:]
            g = normal*weights
            g[((angles[i]<=limits[:,0]+1e-5)&(g<0)) | ((angles[i]>=limits[:,1]-1e-5)&(g>0))] = 0
            step = np.clip(g*(.001-c.dist)/(normal@g+.00005),-.08,.08)
            angles[i] = np.clip(angles[i]+step,*limits.T)
            changed.add(i)
            for sign in (-1,1):
                for j in range(i+sign, -1 if sign < 0 else len(q), sign):
                    prev = angles[j-sign]
                    factor = np.exp(-.5*((j-i)/1.5)**2) if abs(j-i)<6 else 0.
                    new = np.clip(angles[j]+factor*step,np.maximum(limits[:,0],prev-speed),
                                  np.minimum(limits[:,1],prev+speed))
                    if np.array_equal(new,angles[j]):
                        break
                    angles[j] = new
                    changed.add(j)
        if not changed:
            break
        active = sorted(changed,reverse=iteration%2==0)
    # Four residual left arm/hip intersections in the pinned 50 Hz bank.
    # A short shoulder offset avoids the local minimum of the contact projection.
    offsets = {"run2_subject1": (4670, "left_shoulder_roll_joint", .30),
               "walk3_subject4": (10964, "left_shoulder_pitch_joint", -.30)}
    if name in offsets:
        center, joint, amplitude = offsets[name]
        angles[:,opensprite.JOINT_NAMES.index(joint)] += amplitude*np.exp(-.5*((np.arange(len(q))-center)/4)**2)
    if name == 'run2_subject1':
        arm = slice(14,21)
        angles[2899:2908,arm] = np.linspace(angles[2899,arm], angles[2907,arm], 9)
        angles[:,15] += .5*np.exp(-.5*((np.arange(len(q))-2903)/4)**2)
    angles[:] = strict_float32_angles(angles,limits)
    ratio = float(np.max(abs(np.diff(angles,axis=0))*50/speeds))
    if ratio > 1 or np.any(angles < limits[:,0]) or np.any(angles > limits[:,1]):
        raise ValueError("Joint constraints failed after contact correction")
    return ratio


def refine(path):
    file = PARTS/(path.stem+'.npz')
    report = json.loads(file.with_suffix('.json').read_text())
    if (digest(path) != report['source_sha256'] or digest(file) != report['file_sha256']
            or report['solver_sha256'] != digest(Path(__file__).with_name('retarget_lafan40.py'))):
        raise ValueError(f"Stale IK output for {path}")
    m, joints, limits, speeds = robot_contract()
    with np.load(file) as z:
        q = z['qpos']
        if (tuple(z['joint_names']) != opensprite.JOINT_NAMES or float(z['fps']) != 50
                or str(z['asset_revision']) != opensprite.source.ASSET_REVISION):
            raise ValueError(f"Wrong asset for {path}")
    count = len(path.read_bytes().splitlines())
    n = len(np.arange(0., (count-1)/30., .02))
    if (q.shape != (n,38) or not np.isfinite(q).all() or count != report['raw_frames']
            or not np.allclose(np.linalg.norm(q[:,3:7],axis=1), 1, atol=1e-5)):
        raise ValueError(f"Invalid trajectory for {path}")
    for _ in range(2):
        separate(m, q, limits)
    q[:,7:], report['final_refinement'] = refine_angles(q[:,7:], limits, speeds)
    report['final_speed_ratio'] = resolve_contacts(m, q, limits, speeds, path.stem)
    # Refit vertical trajectory with a smooth acceleration penalty and a hard floor.
    d = mj.MjData(m)
    ids = np.flatnonzero(m.geom_contype | m.geom_conaffinity)
    box = m.geom_type[ids] == mj.mjtGeom.mjGEOM_BOX
    cap = m.geom_type[ids] == mj.mjtGeom.mjGEOM_CAPSULE
    size = m.geom_size[ids]
    floor = np.empty(n)
    for i, pose in enumerate(q):
        d.qpos[:] = pose
        mj.mj_kinematics(m, d)
        z = abs(d.geom_xmat[ids,6:])
        radius = size[:,0]+cap*z[:,2]*size[:,1]
        radius[box] = (z[box]*size[box]).sum(1)
        floor[i] = pose[2] - (d.geom_xpos[ids,2]-radius).min() + .0005
    D = sparse.diags([1.,-2.,1.],[0,1,2],shape=(n-2,n),format='csc')
    I = sparse.eye(n,format='csc')
    qp = osqp.OSQP()
    # Remove sustained clearance offsets while retaining short airborne phases.
    gap = np.maximum(0.,q[:,2]-floor)
    baseline = grey_opening(gap,size=23,mode='constant',cval=0.)
    z_goal = floor + np.maximum(0., gap-gaussian_filter1d(baseline,2.))
    qp.setup(P=sparse.triu(I+10*(D.T@D),format='csc'),q=-z_goal,A=I,l=floor,
             u=np.full(n,np.inf),eps_abs=1e-7,eps_rel=1e-7,verbose=False)
    result = qp.solve()
    if result.info.status_val != 1:
        raise ValueError(result.info.status)
    q[:,2] = np.maximum(result.x, floor)
    q = q.astype('f')
    quality = geometry_quality(m, q)
    report['final_quality'] = quality
    report['peak_vertical_m_s'] = float(np.max(abs(np.diff(q[:,2])))*50)
    report['peak_vertical_m_s2'] = float(np.max(abs(np.diff(q[:,2],n=2)))*2500)
    if (not np.isfinite(q).all() or quality['minimum_collision_z_m'] < 0
            or quality["self_fraction_below_minus_1cm"] or not report['final_refinement']['constraints_passed']):
        raise ValueError(path)
    print(path.stem, n, quality["self_minimum_signed_distance_m"], quality["self_fraction_below_minus_1cm"], flush=True)
    return q, report


if __name__ == '__main__':
    files = sources()
    with ProcessPoolExecutor(6) as pool:
        poses, reports = zip(*pool.map(refine,files))
    lengths = list(map(len,poses))
    if sum(lengths) != 441120 or sum(r['raw_frames'] for r in reports) != 264705:
        raise ValueError("Incomplete LAFAN1 bank")
    target = DATA/'opensprite.npz'
    tmp = DATA/'staging.npz'
    np.savez(tmp,qpos=np.concatenate(poses), joint_names=opensprite.JOINT_NAMES, fps=50.,
             motion_names=[f.stem for f in files], motion_lengths=lengths,
             asset_revision=opensprite.source.ASSET_REVISION)
    tmp.replace(target)
    summary = dict(clips=len(files), frames=sum(lengths), sha256=digest(target),
                   packer_sha256=digest(Path(__file__)), reports=reports)
    (DATA/'quality.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(target, summary['sha256'])
