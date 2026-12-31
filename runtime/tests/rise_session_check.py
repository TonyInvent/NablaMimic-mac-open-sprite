"""Exercise the rise launcher with in-memory peers and recorded sensor samples."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import rise_session as r
import transport_timing as timing


class Peer:
    def __init__(self,positions=None,torques=None):
        self.packets=[]
        self.n=0
        self.positions=positions or {}
        self.torques=torques or {}

    def recv(self,size):
        self.n+=1
        return (r.HEADER.pack(b"SPRT",2,1,self.n,epoch+self.n*20000000,r.order_hash(cfg.motors))
                +self.positions.get(self.n,sensor)[:62].astype("<f8").tobytes()
                +self.torques.get(self.n,np.zeros(31)).astype("<f8").tobytes())

    def sendall(self,packet):
        self.packets.append(packet)


class SessionTests(unittest.TestCase):
    def test_wrist_cap_is_feedback_only(self):
        import csv
        from qualify_xsoma import PROFILE
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            r.prepare(cfg,out)
            def table(folder):
                with (folder/"motors.tsv").open() as stream:
                    return list(csv.DictReader(stream,delimiter="\t"))
            changed=set()
            for src,dst in zip(table(PROFILE),table(out),strict=True):
                for key in ("commissioning_torque_cap_nm","mechanical_peak_torque_nm",
                            "rated_torque_nm","torque_min_nm","torque_max_nm"):
                    self.assertEqual(src[key],dst[key])
                if src["feedback_torque_cap_nm"]!=dst["feedback_torque_cap_nm"]:
                    changed.add(dst["motor_name"])
                    self.assertEqual(float(dst["feedback_torque_cap_nm"]),3.)
            self.assertEqual(changed,{f"{side}_wrist_{axis}_motor" for side in ("left","right")
                                      for axis in ("pitch","roll")})

    def test_post_calibration_accel_clipping(self):
        import socket
        import struct
        import qualify_sling as sling
        from unittest.mock import Mock

        # Keep a nonzero gyro through a clipped burst, a clean frame and another burst.
        dt=1_250_000
        base=1_000_000_000
        sock=Mock()
        def frames():
            for i in range(4035):
                counts=[0,0,-8192,0,0,0]
                if i>4000:
                    counts[3]=500
                    if i!=4017:
                        counts[(i-4001)%3]=32767
                payload=struct.pack(">H7h",(65500+1250*i)%65536,*counts,32767)
                packet=struct.pack("=IBBxx",1,16,1)+payload+bytes(48)
                meta=[(socket.SOL_SOCKET,35,struct.pack("=qq",*divmod(base+i*dt,10**9)))]
                yield packet,meta,0,None
        sock.recvmsg.side_effect=frames()
        stats={}
        stamps=range(base,base+4035*dt,dt)
        with patch.object(sling.time,"time_ns",side_effect=stamps),r.Fusion("supine") as f:
            stream=sling.imu_stream(sock,f,stats)
            _,initial=next(stream)
            for _ in range(33):
                _,last=next(stream)
            self.assertNotEqual(initial[3:],last[3:])
            self.assertEqual(stats["calibration_samples"],4001)
            self.assertEqual(stats["accel_clip"]["samples"],32)
            self.assertEqual(sum(stats["accel_clip"]["axes"].values()),32)
            self.assertEqual(stats["accel_clip"]["max_duration_ns"],20_000_000)
            self.assertEqual(stats["accel_clip"]["first"]["endpoint_axes"],["ax"])
            with self.assertRaisesRegex(ValueError,"Persistent OpenIMU"):
                next(stream)
            self.assertEqual(stats["fusion_fault"]["sample"],4035)
            self.assertTrue(f.failed)

    def test_imu_invalid_after_calibration(self):
        for axis,end in [(i,-32768) for i in range(6)]+[(j,32767) for j in range(3,6)]:
            with self.subTest(axis=axis,end=end),r.Fusion("supine") as f:
                for i in range(4001):
                    f.add(1+i*1250000,[0,0,-8192,0,0,0])
                counts=[32767,0,-8192,0,0,0]
                counts[axis]=end
                with self.assertRaisesRegex(ValueError,"saturated OpenIMU"):
                    f.add(5001250001,counts)
                self.assertTrue(f.failed)

    def test_imu_endpoint_evidence_and_latch(self):
        import socket
        import struct
        import qualify_sling as sling
        from unittest.mock import Mock

        for axis,name in enumerate(("ax","ay","az","gx","gy","gz")):
            for end in (-32768,32767):
                sock=Mock()
                frames=[]
                for i in range(18):
                    counts=[0,0,-8192,0,0,0]
                    if i==17:
                        counts[axis]=end
                    tick=(60000+1250*i)%65536
                    payload=struct.pack(">H7h",tick,*counts,-32768)
                    frame=struct.pack("=IBBxx",1,16,1)+payload+bytes(48)
                    meta=[(socket.SOL_SOCKET,35,struct.pack("=qq",1,1250000*i))]
                    frames.append((frame,meta,0,None))
                sock.recvmsg.side_effect=frames
                stats={}
                with patch.object(sling.time,"time_ns",return_value=1022000000), \
                        patch.object(sling,"clock",return_value=5022000000), r.Fusion("supine") as fusion:
                    with self.assertRaisesRegex(ValueError,"saturated OpenIMU"):
                        next(sling.imu_stream(sock,fusion,stats))
                    with self.assertRaisesRegex(ValueError,"latched"):
                        fusion.add(1022500000,[0,0,-8192,0,0,0])
                fault=stats["fusion_fault"]
                self.assertEqual((stats["samples"],fault["sample"]),(17,18))
                self.assertEqual(fault["frame"]["endpoint_axes"],[name])
                self.assertEqual(fault["frame"]["raw_counts"][name],end)
                self.assertEqual(fault["frame"]["payload_hex"],payload.hex())
                self.assertEqual(fault["frame"]["rx_monotonic_ns"],5021250000)
                self.assertEqual(fault["observed_monotonic_ns"],5022000000)
                self.assertEqual([f["tick_us"] for f in fault["previous"]],
                                 [(60000+1250*i)%65536 for i in range(1,17)])
                self.assertTrue(all(not f["endpoint_axes"] for f in fault["previous"]))

    def test_ssh_preflight_requires_tty_phrase_and_onsite_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            lock=out/"test.lock"
            lock.touch()
            r.save(out/"report.json",dict(boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()))
            (out/"capture.log").write_text(str(out.resolve())+"\n")
            original=r.trial
            def fake_trial(cfg,sensor,folder,powered,**kwargs):
                self.assertTrue(powered, "Start repeated the disabled rehearsal")
                if powered:
                    return original(cfg,sensor,folder,powered,**kwargs)
            with patch.dict(r.os.environ,{"SSH_CONNECTION":"test"}), patch.object(r,"LOCK",lock), \
                    patch.object(r.qualification,"verified",return_value=(out,out)), \
                    patch.object(r,"baseline",return_value=sensor),patch.object(r,"prepare"), \
                    patch.object(r.os,"sched_getaffinity",return_value={3}), \
                    patch.object(r.sys.stdin,"isatty",return_value=True) as tty, \
                    patch.object(r.sys.stdout,"isatty",return_value=True), \
                    patch.object(r,"simulate",side_effect=AssertionError("Repeated simulations")), \
                    patch.object(r,"trial",side_effect=fake_trial), \
                    patch("builtins.input",return_value="cancel") as phrase, \
                    patch("xbox.Xbox"),patch.object(r,"check_xbox",return_value={}), \
                    patch.object(r,"confirm_onsite",side_effect=ValueError("no physical confirmation")) as physical, \
                    patch.object(r,"can_snapshot") as snapshot,patch.object(r,"transport") as transport:
                with self.assertRaisesRegex(ValueError,"Cancelled"):
                    r.main(cfg,"--start",out,out)
                physical.assert_not_called()
                phrase.return_value="RISE BATTERY"
                tty.return_value=False
                with self.assertRaisesRegex(ValueError,"Operator preflight"):
                    r.main(cfg,"--start",out,out)
                tty.return_value=True
                with self.assertRaisesRegex(ValueError,"no physical confirmation"):
                    r.main(cfg,"--start",out,out)
                physical.assert_called_once()
                self.assertFalse(physical.call_args.kwargs["dry_run"])
                snapshot.assert_not_called()
                transport.assert_not_called()

    def test_operator_diagnostic_has_no_can_or_authorization(self):
        with tempfile.TemporaryDirectory() as tmp, patch("xbox.Xbox"), \
                patch.object(r.sys.stdin,"isatty",return_value=True), \
                patch.object(r.sys.stdout,"isatty",return_value=True), \
                patch.object(r,"check_xbox"),patch.object(r,"trial") as trial, \
                patch.object(r,"confirm_onsite",return_value=dict(dry_run=True)) as gesture, \
                patch.object(r,"can_snapshot") as snapshot:
            self.assertEqual(r.main(cfg,"--check-operator",None,Path(tmp)),0)
            self.assertTrue(gesture.call_args.kwargs["dry_run"])
            trial.assert_not_called()
            snapshot.assert_not_called()

    def test_stale_rehearsal_rejected_after_confirmation(self):
        with patch.object(r.sys.stdin,"isatty",return_value=True), \
                patch.object(r.sys.stdout,"isatty",return_value=True):
            with self.assertRaisesRegex(ValueError,"Stale rehearsal"):
                r.check_request(r.time.monotonic()-1)

    def test_supervisor_restores_scheduler_after_transport_error(self):
        rt=r.rt
        for policy in (rt.os.SCHED_RR,rt.os.SCHED_OTHER):
            info={}
            with patch.object(rt.os,"sched_getaffinity",return_value={3}), \
                    patch.object(rt.os,"sched_setscheduler") as change, \
                    patch.object(rt.os,"sched_getscheduler",side_effect=[rt.os.SCHED_OTHER,policy,rt.os.SCHED_OTHER]), \
                    patch.object(rt.os,"sched_getparam",side_effect=[rt.os.sched_param(v) for v in
                        ([0,1,0] if policy==rt.os.SCHED_RR else [0,0])]):
                with self.assertRaisesRegex(ValueError,"test interruption" if policy==rt.os.SCHED_RR else "scheduler mismatch"):
                    with rt.supervisor_window(info):
                        self.assertEqual(info["supervisor_schedule"]["priority"],1)
                        raise ValueError("test interruption")
                self.assertTrue(info["supervisor_restored"])
                self.assertEqual([call.args for call in change.call_args_list],
                    [(0,rt.os.SCHED_RR,rt.os.sched_param(1)),(0,rt.os.SCHED_OTHER,rt.os.sched_param(0))])

    def test_bounded_replay_restores_gc(self):
        import gc
        enabled=gc.isenabled()
        with self.assertRaisesRegex(RuntimeError,"interrupt"):
            with r.rt.bounded_replay():
                self.assertFalse(gc.isenabled())
                raise RuntimeError("interrupt")
        self.assertEqual(gc.isenabled(),enabled)

    def test_timing_trace_keeps_last_complete_and_incomplete_rows(self):
        import qualify_xsoma as x
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            row=[None]*len(x.TIMING_FIELDS)
            row[0],row[1],row[14]=77,1,19778697
            info={"_timing":[row,[78]+[None]*(len(row)-1)]}
            x.save_timing(info,d)
            self.assertEqual(info["longest_feedback_to_target"]["sequence"],77)
            self.assertEqual(info["timing_rows"],2)
            self.assertEqual(len((d/"stage-timing.csv").read_text().splitlines()),3)
            self.assertNotIn("_timing",info)

    def test_compute_schedule_requires_both_thread_readbacks(self):
        rt=r.rt
        layout={888:[4],889:[5]}
        for policy,priority in ((rt.os.SCHED_RR,1),(rt.os.SCHED_OTHER,0),(rt.os.SCHED_RR,2)):
            with patch.object(rt.os,"sched_getaffinity",return_value={3}), \
                    patch.object(rt,"actor_layout",return_value=layout), \
                    patch.object(rt.os,"sched_setscheduler") as promote, \
                    patch.object(rt.os,"sched_getscheduler",side_effect=[rt.os.SCHED_RR,policy]), \
                    patch.object(rt.os,"sched_getparam",side_effect=[rt.os.sched_param(1),rt.os.sched_param(priority)]):
                info={}
                if policy==rt.os.SCHED_RR and priority==1:
                    rt.configure_compute(888,info)
                    self.assertEqual(info["actor"],layout)
                    self.assertEqual(info["supervisor_cpu"],3)
                    self.assertEqual(info["compute_schedule"],{
                        t:dict(cpu=cpus[0],policy="SCHED_RR",priority=1) for t,cpus in layout.items()})
                else:
                    with self.assertRaisesRegex(ValueError,"scheduler mismatch"):
                        rt.configure_compute(888,info)
                self.assertEqual([c.args for c in promote.call_args_list],
                                 [(tid,rt.os.SCHED_RR,rt.os.sched_param(1)) for tid in layout])

    def test_compute_schedule_rejects_layout_change_or_missing_permission(self):
        rt=r.rt
        layout={888:[4],889:[5]}
        with patch.object(rt.os,"sched_getaffinity",return_value={3}), \
                patch.object(rt,"actor_layout",side_effect=[layout,{888:[4],890:[5]},layout]), \
                patch.object(rt.os,"sched_setscheduler") as promote:
            with self.assertRaisesRegex(ValueError,"threads changed"):
                rt.configure_compute(888,{})
            promote.side_effect=PermissionError
            with self.assertRaises(PermissionError):
                rt.configure_compute(888,{})

    def test_fixed_delay_cap_uses_inclusive_p99_and_never_rounds_up(self):
        for ns,levels in ((1_999_999,[0]),(5_999_999,[0,4]),(6_000_000,[0,6]),
                          (11_999_999,[0,6,10]),(12_122_100,[0,6,12]),
                          (17_000_000,[0,6,12,16]),(19_999_999,[0,6,12,18])):
            self.assertEqual(timing.fixed_profile([ns]*400)["fixed_ms"],levels)
        values=[12_000_000]*396+[18_000_000]*4
        profile=timing.fixed_profile(values)
        self.assertAlmostEqual(profile["p99_ms"],12.06)
        self.assertEqual(profile["fixed_ms"],[0,6,12])
        self.assertEqual(profile["above_p99"],4)
        self.assertEqual(profile["max_ms"],18)
        for bad in (values[:-1],values+[1],[0]*400,values[:-1]+[20_000_000]):
            with self.assertRaises(ValueError):
                timing.fixed_profile(bad)

    def test_fractional_timing_preserves_step_boundaries_and_rejects_invalid_input(self):
        ns=[0,1,1_999_999,2_000_000,12_500_000,19_999_999]+[0]*794
        steps,weights=r.rise_loop.split_delays(ns)
        self.assertEqual(steps[:6],(0,0,0,1,6,9))
        self.assertEqual(weights[:6],[0.,.0000005,.9999995,0.,.25,.9999995])
        for bad in (ns[:-1],ns+[1],[-1]*800,[20_000_000]*800,[True]*800,[1.5]*800):
            with self.assertRaises(ValueError):
                r.rise_loop.split_delays(bad)

    def test_measured_preflight_uses_both_raw_schedules_and_requires_both_to_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for source in ("rehearsal","xsoma/normal"):
                folder=root/source
                folder.mkdir(parents=True)
                r.save(folder/"can.json",dict(passed=True,motor_enable_attempts=0,
                       coherent_action_groups=cfg.rise_ticks if source=="rehearsal" else 400,deadline_misses=0,
                       motors={str(i):dict(final_disabled=True) for i in range(31)}))
                (folder/"can.json.tx.csv").write_bytes(b"test")
            groups=[([10_000_001+i]*n,[12_500_001+i]*n,[12_000_000]*n) for i,n in enumerate((cfg.rise_ticks,400))]
            def model(*args,delays_ns,**kwargs):
                passed=delays_ns is None or delays_ns[0]<12_500_001
                return dict(passed=passed,reason="test",events=[],delay_ms=2*args[2])
            with patch.object(timing,"measured_groups",side_effect=groups), \
                    patch.object(r.rise_loop,"run",side_effect=model) as run:
                self.assertFalse(r.simulate(cfg,sensor,root,measured=True))
            extra = 251 if cfg.rise_ticks == 600 else 0
            self.assertEqual([c.kwargs["delays_ns"] for c in run.call_args_list],
                             [groups[0][j]+groups[1][j]+groups[1][j][:extra] for j in (0,1)]+[None,None,None])
            summary=r.read(root/"transport.json")
            self.assertFalse(summary["measured_passed"])
            self.assertTrue(summary["fixed_passed"])

    def test_trace_requires_complete_disabled_groups(self):
        header=("powered,group,sequence,feedback_ns,call_begin_ns,hardware_received_ns,hardware_raw_ns,"
                "interface,motor_id,accept_ns,realtime_before_ns,software_realtime_ns,call_end_ns\n")
        rows=[f"0,1,{i},{i*20000000},{i*20000000+j},{i*20000000+j+1000},100,bus,{j},"
              f"{i*20000000},12345,12349,{i*20000000+j+8}\n"
              for i in range(2,402) for j in (1,2)]
        inventory={("bus",1),("bus",2)}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.csv"
            path.write_text(header+"".join(rows))
            self.assertEqual(timing.measured_groups(path,inventory),([1]*400,[1002]*400,[14]*400))
            for bad in (rows[:-1],rows[:-2],rows+[rows[0]],["1"+rows[0][1:]]+rows[1:],
                        [rows[0].replace(",12349,",",0,")]+rows[1:],
                        [rows[0].replace(",12349,",",20012345,")]+rows[1:],
                        [rows[0].replace(",40001001,",",60000000,")]+rows[1:]):
                path.write_text(header+"".join(bad))
                with self.assertRaises(ValueError):
                    timing.measured_groups(path,inventory)

    def test_measured_runs_are_disabled_and_failed_model_blocks_start(self):
        prior=dict(passed=True,attempts=0,disabled=31,tx={"passed":True},mode="--poll-disabled")
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            lock=out/"test.lock"
            lock.touch()
            (out/"report.json").write_text(r.json.dumps(dict(
                boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip())))
            for tag in ("normal","delay"):
                folder=out/"xsoma"/tag
                folder.mkdir(parents=True)
                r.save(folder/"report.json",prior)
            with patch.object(r,"LOCK",lock), patch.object(r,"baseline",return_value=sensor), \
                    patch.object(r.os,"sched_getaffinity",return_value={3}), \
                    patch.object(r.sys.stdin,"isatty",return_value=True), \
                    patch.object(r.sys.stdout,"isatty",return_value=True), \
                    patch.object(r,"trial") as trial, patch.object(r,"simulate") as simulate, \
                    patch.object(r.qualification,"publish") as publish:
                for mode in ("--qualify","--qualify-stop10"):
                    for passed in (False,True):
                        publish.reset_mock()
                        trial.reset_mock()
                        simulate.reset_mock()
                        simulate.return_value=passed
                        self.assertEqual(r.main(cfg,mode,out,out),0 if passed else 2)
                        trial.assert_called_once_with(cfg,sensor,out/"rehearsal",False)
                        simulate.assert_called_once_with(cfg,sensor,out,measured=True,parallel=True)
                        self.assertEqual(publish.called, passed and mode=="--qualify" and (cfg.toe_v1 or cfg.landing_phase))

    def test_pose_change_requires_simulation_and_blocks_predicted_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            r.save(out/"report.json",{})
            (out/"capture.log").write_text(str(out.resolve())+"\n")
            previous=sensor.copy()
            previous[0]+=.02
            with patch.object(r.qualification,"verified",return_value=(out,out)), \
                    patch.object(r,"baseline",return_value=previous), \
                    patch.object(r,"simulate",return_value=False) as sim:
                with self.assertRaisesRegex(ValueError,"Predicted feedback trip"):
                    r.check_start_pose(cfg,sensor,out,out)
                sim.assert_called_once_with(cfg,sensor,out,measured=True,parallel=True,timing_run=out)
            with patch.object(r.time,"time",return_value=(out/"report.json").stat().st_mtime+121):
                with self.assertRaisesRegex(ValueError,"expired"):
                    r.check_start_pose(cfg,sensor,out,out)

    def test_missing_and_mismatched_qualification(self):
        with tempfile.TemporaryDirectory() as tmp:
            record=Path(tmp)/"qualified.json"
            with patch.object(r.qualification,"RECORD",record):
                with self.assertRaisesRegex(ValueError,"--qualify"):
                    r.qualification.verified(cfg.release)
                r.save(record,dict(run=tmp,capture=tmp,runtime="stale"))
                with patch.object(r.qualification,"evidence",return_value={"runtime":"current"}):
                    with self.assertRaisesRegex(ValueError,"--qualify"):
                        r.qualification.verified(cfg.release)

    def test_parallel_models_reject_bad_or_missing_results(self):
        initial=np.zeros(38)
        cases=[("first_send",0,[1]*800)]
        valid=dict(passed=True,delay_ms=None,delays_ms=[1e-6]*800)
        for index,case in ((1,valid),(0,dict(valid,passed="yes")),
                           (0,dict(valid,delays_ms=[])),(0,dict(valid,delay_ms=0))):
            response=SimpleNamespace(stdout=r.json.dumps(dict(index=index,case=case)))
            with patch.object(r.subprocess,"run",return_value=response), self.assertRaises(ValueError):
                r.parallel_models(cfg,initial,cases)
        with patch.object(r.subprocess,"run",side_effect=r.subprocess.TimeoutExpired("case",120)), \
                self.assertRaises(r.subprocess.TimeoutExpired):
            r.parallel_models(cfg,initial,cases)

    def test_six_cases_share_five_cpus_and_preserve_order(self):
        cpus={}
        def worker(cmd,**kwargs):
            job=r.json.loads(kwargs["input"])
            i=job["index"]
            cpus[i]=int(cmd[2])
            case=dict(passed=i!=5,delay_ms=job["delay"]*2)
            if job["schedule"] is not None:
                case.update(delay_ms=None,delays_ms=[v/1e6 for v in job["schedule"]])
            return SimpleNamespace(stdout=r.json.dumps(dict(index=i,case=case)))
        profile=r.fixed_profile([14_617_512]*600)
        cases=[("first_send",0,[100]),("last_receipt",0,[200])]
        cases.extend(("fixed",ms//2,None) for ms in profile["fixed_ms"])
        with patch.object(r.subprocess,"run",side_effect=worker):
            models=r.parallel_models(cfg,np.zeros(38),cases)
        self.assertEqual([m["delay_ms"] for m in models],[None,None,0,6,12,14])
        self.assertEqual(cpus,{0:0,1:1,2:2,3:3,4:4,5:0})
        self.assertFalse(models[-1]["passed"])

    def test_parallel_models_retain_negative_result(self):
        def worker(*args,**kwargs):
            job=r.json.loads(kwargs["input"])
            case=dict(passed=job["index"]!=1,delay_ms=job["delay"]*2)
            return SimpleNamespace(stdout=r.json.dumps(dict(index=job["index"],case=case)))
        with patch.object(r.subprocess,"run",side_effect=worker):
            models=r.parallel_models(cfg,np.zeros(38),[("fixed",i,None) for i in (0,3,6)])
        self.assertEqual([m["passed"] for m in models],[True,False,True])

    def test_waist_roll_acceleration_only(self):
        for sign in (-1,1):
            guard=r.WaistRollGuard(cfg)
            i,j=guard.motor,guard.joint
            x=np.zeros(62)
            target=np.zeros(31)
            target[j]=sign*.54
            x[31+i]=sign*.9*guard.full_reduction
            center=guard.ratio*x[31+i]
            bounded=guard.apply(x,target.copy(),"RISE")
            self.assertAlmostEqual(bounded[j],(center+target[j])/2)
            np.testing.assert_array_equal(np.delete(bounded,j),np.zeros(30))
            np.testing.assert_array_equal(guard.apply(x,-target.copy(),"RISE"),-target)
            np.testing.assert_array_equal(guard.apply(x,target.copy(),"TRANSFER"),target)
            self.assertIsNone(guard.previous)
            x[31+i]=sign*.2*guard.full_reduction
            np.testing.assert_array_equal(guard.apply(x,target.copy(),"RISE"),target)
            x[31+i]=sign*(guard.limit+.001)
            with self.assertRaisesRegex(ValueError,"speed profile"):
                guard.apply(x,target,"RISE")

    def test_waist_preemptive_reduction_and_auto_release(self):
        guard=r.WaistRollGuard(cfg)
        x=np.zeros(62)
        target=np.zeros(31)
        target[guard.joint]=.54
        x[31+guard.motor]=-2.158
        guard.apply(x,target.copy(),"RISE")
        x[31+guard.motor]=2.681
        limited=guard.apply(x,target.copy(),"RISE")
        self.assertAlmostEqual(limited[guard.joint],2.681*guard.ratio)
        np.testing.assert_array_equal(guard.apply(x,target.copy(),"RISE"),target)
        self.assertEqual(guard.adjustments,1)

    def test_waist_rated_warning_without_shutdown(self):
        x=sensor.copy()
        x[31+cfg.motors.index("waist_roll_motor")]=4.5
        self.run_frames(20,stop=20,positions={n:x for n in range(3,14)})
        self.assertEqual([w[-1] for w in self.warnings],["above_rated_speed"])
        self.assertIsNone(self.info["motion_guard"]["first_restriction"])
        self.assertEqual(self.info["states"],19)

    def test_feedback_speed_profile_preserves_waist_response(self):
        for sign in (-1,1):
            guard=r.WaistRollGuard(cfg)
            self.assertAlmostEqual(guard.begin*60/(2*np.pi),48.)
            self.assertAlmostEqual(guard.full_reduction*60/(2*np.pi),60.)
            self.assertAlmostEqual(guard.limit*60/(2*np.pi),70.)
            for rpm,scale in ((45,1.),(48,1.),(54,.5),(60,0.),(66.46,0.)):
                x=np.zeros(62)
                x[31+guard.motor]=sign*rpm*2*np.pi/60
                center=guard.ratio*x[31+guard.motor]
                for direction in (1,-1):
                    target=np.zeros(31)
                    target[guard.joint]=sign*direction*.54
                    expected=target.copy()
                    if direction==1:
                        expected[guard.joint]=center+scale*(target[guard.joint]-center)
                    got=r.WaistRollGuard(cfg).apply(x,target,"RISE")
                    np.testing.assert_allclose(got,expected,atol=1e-12,rtol=0.)

    def test_speed_edges_in_supervisor_simulation_and_pd(self):
        for name,limit,observed in (("waist_roll_motor",70*2*np.pi/60,6.350427078692101),
                                    ("left_hip_yaw_motor",9.765,9.342690406713876),
                                    ("right_hip_yaw_motor",9.765,9.342690406713876)):
            i=cfg.motors.index(name)
            self.assertEqual(cfg.speed[i],limit)
            for sign in (-1,1):
                row=sensor.copy()
                row[31+i]=sign*observed
                edge=row.copy()
                edge[31+i]=sign*limit
                self.run_frames(6,stop=6,positions={3:row,4:edge})
                self.assertEqual(self.info["states"],5)
                self.assertEqual(self.history[-2][7],"normal")
                self.assertEqual(r.rise_loop.limits(cfg,edge)["speed_ratio"],1.)
                bad=edge.copy()
                bad[31+i]=sign*(limit+.0001)
                self.assertGreater(r.rise_loop.limits(cfg,bad)["speed_ratio"],1.)
                with self.assertRaisesRegex(ValueError,"speed outside profile"):
                    self.run_frames(5,stop=5,positions={3:bad})
                with r.XSomaCheck(cfg) as pd:
                    pd.check(row,q)
                    pd.check(edge,q)
                    with self.assertRaisesRegex(RuntimeError,"Feedback overspeed"):
                        pd.check(bad,q)

    def test_can_peak_between_publications(self):
        info=dict(passed=True)
        left,right="left_wrist_roll_motor","right_wrist_yaw_motor"
        report=dict(motors={
            left:dict(monitor_wrist_load=True,wrist_over_rated_samples=1,wrist_over_rated_episodes=1,
                      wrist_rated_nm=.8,wrist_peak_signed_nm=-1.1),
            right:dict(monitor_wrist_load=True,wrist_max_excess_rad=.04,wrist_over_rated_samples=0)})
        self.assertEqual(r.record_wrist_load(info,report),
                         {left:dict(peak_signed_nm=-1.1,rated_nm=.8,samples=1,episodes=1)})
        self.assertTrue(info["passed"])

    def test_native_faults_preserve_supervisor_reason(self):
        info=dict(passed=False,stop="operator")
        a,b="left_wrist_roll_motor","left_wrist_pitch_motor"
        report=dict(motors={
            a:dict(drive_fault=dict(reason="overload",observed_monotonic_ns=120)),
            b:dict(drive_fault=dict(reason="over_current",observed_monotonic_ns=95)),
            "left_hip_pitch_motor":dict(drive_fault=None)})
        faults=r.record_drive_faults(info,report)
        self.assertEqual(set(faults),{a,b})
        self.assertEqual(info["stop"],"operator")
        self.assertEqual(info["first_drive_fault_axis"],b)
        self.assertFalse(info["passed"])

    def test_clean_drive_report_does_not_create_fault(self):
        info=dict(passed=True)
        self.assertFalse(r.record_drive_faults(info,dict(motors={n:dict(drive_fault=None)
                                                                for n in cfg.motors})))
        self.assertTrue(info["passed"])
        self.assertNotIn("first_drive_fault_axis",info)

    def run_frames(self,count,*,drop=None,stop=None,bad=None,positions=None,unsteady=(),torques=None):
        from motion_controller.core import Pad
        peer=self.peer=Peer(positions,torques)
        self.warnings=[]
        self.history=r.deque(maxlen=1000)
        info=self.info=dict(events=[],missing_pad_samples=0)
        xbox=SimpleNamespace(axes={5:0},buttons={},ids=())
        class PadSource:
            axes=xbox.axes
            buttons=xbox.buttons
            ids=xbox.ids
            def __call__(self):
                return Pad(connected=peer.n!=drop,stop=peer.n==stop)
        class Pipe:
            def sendall(self,data):
                self.tick=r.REQUEST.unpack(data)[0]
            def recv(self,size):
                if self.tick==bad:
                    return r.RESULT.pack(self.tick,0,0,0,0,0.,0.,0.,*([100.]*31))
                # Static disabled feedback never transitions into standing.
                mode=0 if stop is None or self.tick<430 else 1 if self.tick<480 else 2
                return r.RESULT.pack(self.tick,mode,peer.n not in unsteady,0,0,0.,0.,0.,*q)
        def readings():
            for n in range(count+1):
                yield epoch+n*20000000,sensor[62:]
        sock=object()
        with patch.object(r.select,"select",return_value=([sock,peer],[],[])), \
                patch.object(r.rt,"check_lease"),patch.object(r,"clock",side_effect=lambda:epoch+peer.n*20000000+500000):
            r.drive(cfg,peer,Pipe(),sock,readings(),PadSource(),q,None,info,stop is not None,
                    self.warnings.append,history=self.history)

    def test_wrist_position_telemetry_only(self):
        for name in r.WristFeedback.names:
            j=cfg.motors.index(name)
            for edge,hard in ((cfg.motor_low[j],cfg.hard_low[j]),(cfg.motor_high[j],cfg.hard_high[j])):
                sample=sensor.copy()
                sample[j]=(edge+hard)/2
                boundary=sample.copy()
                boundary[j]=hard
                self.run_frames(7,stop=7,positions={2:sample,3:sample,5:boundary})
                stats=self.info["wrist_warnings"][name]
                self.assertEqual(self.warnings,[])
                self.assertEqual(stats["samples"],3)
                self.assertEqual(stats["phase_samples"],{"STARTUP":1,"RISE":2})
                excess=np.deg2rad(50)-(.7 if name.endswith("_roll_motor") else .735)
                self.assertAlmostEqual(stats["peak_excess_rad"],excess)
                self.assertEqual(self.info["states"],6)
                self.assertEqual(self.peer.packets[-1],r.STOP)
                for packet in self.peer.packets[:-1]:
                    cfg.check_preview(r.TARGET.unpack(packet)[7:38],sensor[:31])
                with r.XSomaCheck(cfg) as check:
                    for row in (sample,boundary):
                        metrics=check.check(row,q)
                        self.assertGreaterEqual(metrics[0,j],.05-1e-10)

    def test_warnings_isolated_through_handoff(self):
        self.run_frames(487,stop=487)
        nominal=self.peer.packets
        both=sensor.copy()
        for name in r.WristFeedback.names:
            j=cfg.motors.index(name)
            both[j]=(cfg.motor_high[j]+cfg.hard_high[j])/2
        self.run_frames(487,stop=487,positions={n:both for n in range(3,487)})
        self.assertEqual(nominal,self.peer.packets)
        self.assertEqual(self.warnings,[])
        self.assertIsNone(self.info["motion_guard"]["first_restriction"])
        self.assertEqual(self.info["motion_guard"]["level"],"operator_stop")
        for stats in self.info["wrist_warnings"].values():
            self.assertEqual(stats["episodes"],1)
            self.assertEqual(stats["phase_samples"],{"RISE":430,"TRANSFER":50,"VELOCITY":4})

    def test_separate_warning_clocks(self):
        values={}
        for i,name in enumerate(r.WristFeedback.names):
            row=np.zeros(31)
            j=cfg.motors.index(name)
            row[j]=-1.
            values.update({n:row for n in range(3+i*5,8+i*5)})
        self.run_frames(cfg.rise_ticks+1,torques=values)
        status=self.info["motion_guard"]
        self.assertEqual(status["warning_samples"],20)
        self.assertFalse(status["balance_only"])
        self.assertEqual(status["level"],"normal")

    def test_signed_torque_independent_of_position_and_gain(self):
        self.run_frames(12,stop=12)
        nominal=self.peer.packets
        for name in self.info["wrist_load"]:
            j=cfg.motors.index(name)
            for sign in (-1,1):
                at_rating=np.zeros(31)
                at_rating[j]=sign*cfg.rated_torque[j]
                high=at_rating*1.1
                torques={n:high for n in range(3,9)}
                torques[2]=at_rating
                self.run_frames(12,stop=12,torques=torques)
                self.assertEqual(nominal,self.peer.packets)
                self.assertEqual(self.info["wrist_load"][name]["above_rated"],6)
                self.assertEqual(self.warnings[0][2],high[j])
                restriction=self.info["motion_guard"]["first_restriction"]
                if cfg.v2 and name in r.WristFeedback.names:
                    self.assertEqual([e[-1] for e in self.warnings],["torque"])
                    self.assertIsNone(restriction)
                else:
                    self.assertEqual([e[-1] for e in self.warnings],["torque","balance_only"])
                    self.assertEqual(restriction["sample"],8)
                self.assertFalse(any(v["samples"] for v in self.info["wrist_warnings"].values()))

    def test_hip_saturation_preserves_supervisor_packets(self):
        if not cfg.v2:
            self.skipTest("V2 only")
        self.run_frames(534,stop=534)
        reference=self.peer.packets
        for sign in (-1.,1.):
            saturated=np.zeros(31)
            for name in r.HIP_MOTORS:
                saturated[cfg.motors.index(name)]=sign*28.
            self.run_frames(534,stop=534,torques={i:saturated for i in range(3,534)})
            self.assertEqual(reference,self.peer.packets)
            self.assertIsNone(self.info["motion_guard"]["first_restriction"])

    def test_hip_saturation_report(self):
        info={}
        m=dict(feedback_torque_full_scale_samples=123,first_torque_excursion_raw=4095,
               first_torque_excursion_rx_monotonic_ns=1234,fault_manager=dict(warning_episodes=2))
        report=dict(motors={n:m for n in cfg.motors})
        alerts=r.record_hip_saturation(info,report)
        self.assertEqual(set(alerts),r.HIP_MOTORS)
        self.assertEqual(alerts["right_hip_roll_motor"],
                         dict(samples=123,episodes=2,first_raw=4095,first_rx_ns=1234))
        self.assertEqual(info["can_hip_saturation"],alerts)

    def test_can_status_scope_and_recorded_wrist_peaks(self):
        if not cfg.v2:
            self.skipTest("V2 only")
        motors={n:dict(feedback_torque_observe_only=n in r.WristFeedback.names or n in r.HIP_MOTORS,
                       fault_manager=dict(local_wrist=n in r.WristFeedback.names,first_stop=None,
                                          hip_status_only=n in r.HIP_MOTORS),
                       monitor_wrist_load=True,feedback_torque_cap_nm=3.,
                       commissioning_torque_cap_nm=2.7) for n in cfg.motors}
        self.assertEqual(len(r.HIP_MOTORS),6)
        for n in r.HIP_MOTORS:
            motors[n].update(commissioning_torque_cap_nm=36.,feedback_torque_cap_nm=27.993162)
        if cfg.v211:
            for side in ("left","right"):
                motors[f"{side}_wrist_yaw_motor"]["commissioning_torque_cap_nm"]=3.
            for side in ("left","right"):
                with patch.dict(motors[f"{side}_wrist_yaw_motor"],commissioning_torque_cap_nm=11.25):
                    with self.assertRaisesRegex(ValueError,"wrist yaw command cap"):
                        r.verify_load_profile(cfg,dict(motors=motors))
        r.verify_load_profile(cfg,dict(motors=motors))
        for n in cfg.motors:
            m=motors[n]
            with patch.dict(m["fault_manager"],local_wrist=n not in r.WristFeedback.names):
                with self.assertRaisesRegex(ValueError,"load profile"):
                    r.verify_load_profile(cfg,dict(motors=motors))
            with patch.dict(m["fault_manager"],hip_status_only=n not in r.HIP_MOTORS):
                with self.assertRaisesRegex(ValueError,"load profile"):
                    r.verify_load_profile(cfg,dict(motors=motors))
            with patch.dict(m,feedback_torque_observe_only=not m["feedback_torque_observe_only"]):
                with self.assertRaisesRegex(ValueError,"load profile"):
                    r.verify_load_profile(cfg,dict(motors=motors))
        self.run_frames(534,stop=534)
        nominal=self.peer.packets
        high=np.zeros(31)
        for axis in r.WristFeedback.names:
            high[cfg.motors.index(axis)]=-3.026862
        self.run_frames(534,stop=534,torques={i:high for i in range(3,534)})
        self.assertEqual(nominal,self.peer.packets)
        self.assertIsNone(self.info["motion_guard"]["first_restriction"])
        self.assertFalse(self.info["motion_guard"]["balance_only"])
        for axis in r.WristFeedback.names:
            self.assertEqual(self.info["wrist_load"][axis]["above_rated"],531)

    def test_invalid_torque_packet(self):
        for value in (np.zeros(0),np.zeros(30),np.zeros(32),np.full(31,np.nan),np.full(31,np.inf)):
            with self.assertRaisesRegex(ValueError,"torque"):
                self.run_frames(cfg.rise_ticks+1,torques={3:value})
            self.assertEqual(len(self.peer.packets),2)
            self.assertEqual(self.info["motion_guard"]["level"],"critical")

    def test_legacy_state_cannot_replace_torque_feedback(self):
        guard=r.MotionGuard(cfg,{},require_torque=True)
        with self.assertRaisesRegex(ValueError,"invalid torque"):
            guard.observe(sensor,1,epoch,"RISE")
        guard=r.MotionGuard(cfg,{})
        guard.observe(sensor,1,epoch,"RISE",torque=np.zeros(31))
        with self.assertRaisesRegex(ValueError,"invalid torque"):
            guard.observe(sensor,2,epoch+20000000,"RISE")

    def test_speed_warning_and_priority(self):
        j=cfg.motors.index("waist_roll_motor")
        for sign in (1,-1):
            near=sensor.copy()
            near[31+j]=sign*.9*cfg.speed[j]
            rows={n:near for n in range(3,9)}
            self.run_frames(cfg.rise_ticks+1,positions=rows)
            status=self.info["motion_guard"]
            self.assertEqual(status["level"],"balance_only")
            self.assertEqual(status["first_restriction"]["elapsed_ms"],100.)
            self.assertEqual(status["first_restriction"]["axis"],cfg.motors[j])
            self.assertEqual([w[-1] for w in self.warnings],["near_speed","balance_only"])
            bad=near.copy()
            bad[31+j]=sign*(cfg.speed[j]+.0001)
            rows[9]=bad
            with self.assertRaisesRegex(ValueError,"speed outside profile"):
                self.run_frames(cfg.rise_ticks+1,positions=rows)
            self.assertEqual(len(self.peer.packets),8)
            self.assertEqual(self.info["motion_guard"]["level"],"critical")
            self.assertEqual(self.info["motion_guard"]["fault"]["axis"],cfg.motors[j])
            self.run_frames(9,stop=9,positions=rows)
            self.assertEqual(self.info["motion_guard"]["level"],"operator_stop")
            self.assertEqual(self.peer.packets[-1],r.STOP)

    def test_invalid_data_after_restriction(self):
        row=sensor.copy()
        j=cfg.motors.index(r.WristFeedback.names[0])
        row[j]=cfg.motor_high[j]+.01
        rows={n:row for n in range(3,9)}
        high=np.zeros(31)
        high[cfg.motors.index("left_wrist_yaw_motor")]=4.
        for val in (np.nan,np.inf,cfg.hard_high[j]+.001):
            rows[9]=row.copy()
            rows[9][j]=val
            with self.assertRaisesRegex(ValueError,"Motor feedback fault"):
                self.run_frames(cfg.rise_ticks+1,positions=rows,torques={n:high for n in range(3,9)})
            self.assertEqual(len(self.peer.packets),8)
            self.assertEqual(self.info["motion_guard"]["level"],"critical")
            json_record=r.json.dumps(self.info,allow_nan=False)
            self.assertIn("critical",json_record)

    def test_real_actor_with_wrist_excursions(self):
        with r.Native(cfg) as ctrl, r.XSomaCheck(cfg) as pd:
            actor=r.Rise(cfg,ctrl,pd)
            for tick in range(100):
                row=sensor.copy()
                if 10<=tick<90:
                    for name in r.WristFeedback.names:
                        j=cfg.motors.index(name)
                        row[j]=cfg.hard_high[j] if tick<50 else cfg.hard_low[j]
                mode,settled,target=actor.evaluate(tick,row)
                self.assertFalse(settled)
                self.assertEqual(r.MODES[mode],"RISE")
                cfg.check_preview(target,row[:31])
            self.assertEqual(pd.calls,100)

    def test_loaded_wrist_recovers_only_after_standing_handoff(self):
        wrist=sensor.copy()
        j=cfg.motors.index("left_wrist_roll_motor")
        wrist[j]=cfg.motor_high[j]+.01
        rows={n:wrist for n in range(3,534)}
        high=np.zeros(31)
        high[cfg.motors.index("left_wrist_yaw_motor")]=-4.
        self.run_frames(534,stop=534,positions=rows,torques={n:high for n in range(3,90)})
        status=self.info["motion_guard"]
        self.assertEqual(status["recoveries"],1)
        self.assertEqual(status["last_recovery"],dict(sample=532,phase="VELOCITY",elapsed_ms=1000.))
        self.assertFalse(status["balance_only"])
        self.assertFalse(status["rearm_required"])
        self.assertEqual(status["level"],"operator_stop")
        self.assertEqual([w[-1] for w in self.warnings],["torque","balance_only","recovered"])
        self.assertTrue(self.info["wrist_warnings"]["left_wrist_roll_motor"]["active"])

    def test_unsteady_or_new_warning_restarts_recovery(self):
        wrist=sensor.copy()
        j=cfg.motors.index("right_wrist_pitch_motor")
        wrist[j]=cfg.motor_low[j]-.01
        waist=sensor.copy()
        i=cfg.motors.index("waist_roll_motor")
        waist[31+i]=cfg.speed[i]*.9
        rows={n:wrist for n in range(3,9)}
        rows[520]=waist
        high=np.zeros(31)
        high[cfg.motors.index("right_wrist_yaw_motor")]=4.
        self.run_frames(644,stop=644,positions=rows,unsteady={550},drop=590,
                        torques={n:high for n in range(3,9)})
        status=self.info["motion_guard"]
        self.assertEqual(status["last_recovery"]["sample"],641)
        self.assertEqual(status["recoveries"],1)

    def test_stops_never_recover(self):
        from motion_controller.core import Pad
        for reason in ("operator","position"):
            guard=r.MotionGuard(cfg,{})
            guard.stop(1,"VELOCITY",reason)
            for i in range(2,100):
                guard.finish_frame(i,i*20000000,"VELOCITY",True,Pad())
            with self.assertRaisesRegex(ValueError,"latched"):
                guard.requests(Pad())
            self.assertEqual(guard.status["recoveries"],0)

    def test_repeated_recovery_and_sample_gap(self):
        from motion_controller.core import Pad
        guard=r.MotionGuard(cfg,{})
        high=np.zeros(31)
        j=cfg.motors.index("left_wrist_yaw_motor")
        high[j]=4.
        for i in range(1,165):
            if i==36:
                continue
            torque=high if i<=6 or 90<=i<=95 else np.zeros(31)
            guard.observe(sensor,i,i*20000000,"VELOCITY",torque=torque)
            guard.finish_frame(i,i*20000000,"VELOCITY",True,Pad())
            if i in (86,145):
                self.assertTrue(guard.status["balance_only"])
            if i in (87,146):
                self.assertTrue(guard.status["rearm_required"])
        self.assertEqual(guard.status["first_restriction"]["sample"],6)
        self.assertEqual(guard.status["recoveries"],2)
        self.assertFalse(guard.status["rearm_required"])

    def test_actor_pose_flag_on_worker_socket(self):
        # The captured supine pose cannot clear a restriction.
        state=Peer().recv(r.TORQUE_STATE_BYTES)[:r.STATE_BYTES]
        state=state[:4]+b"\x01\x00"+state[6:]
        stamp=r.HEADER.unpack_from(state)[4]
        packet=r.REQUEST.pack(0,stamp,state,*sensor[62:],0.,0.,0.,False,False,True,False)
        left,right=r.socket.socketpair(r.socket.AF_UNIX,r.socket.SOCK_SEQPACKET)
        with left,right,patch.object(r,"clock",return_value=stamp+500000):
            left.settimeout(1.)
            left.sendall(packet)
            left.shutdown(r.socket.SHUT_WR)
            r.actor(cfg,right.detach())
            self.assertEqual(left.recv(32),b"ready")
            tick,mode,settled,armed,frame,*values=r.RESULT.unpack(left.recv(r.RESULT.size+1))
            self.assertEqual((armed,frame,*values[:3]),(0,0,0.,0.,0.))
            target=values[3:]
            self.assertEqual((tick,mode,settled),(0,0,0))
            cfg.check_preview(target,sensor[:31])

    def test_alarm_delivery_failure_is_local(self):
        def broken(event):
            raise BrokenPipeError()
        report={}
        observer=r.MotionGuard(cfg,report,broken,require_torque=True)
        name=r.WristFeedback.names[0]
        j=cfg.motors.index(name)
        torque=np.zeros(31)
        torque[j]=-1.
        observer.observe(sensor,3,epoch,"RISE",torque=torque)
        self.assertEqual(report["motion_guard"]["notification_errors"],1)
        self.assertEqual(torque[j],-1.)

    def test_legacy_replay_does_not_infer_load_from_position(self):
        guard=r.MotionGuard(cfg,{},self.fail)
        sample=sensor.copy()
        j=cfg.motors.index("left_wrist_pitch_motor")
        sample[j]=cfg.hard_low[j]
        for n in range(1,101):
            guard.observe(sample,n,epoch+n*20000000,"RISE")
        self.assertEqual(guard.status["wrist_source"],"unavailable")
        self.assertEqual(guard.status["warning_samples"],0)
        self.assertFalse(guard.status["balance_only"])

    def test_wrist_trip_samples_and_feedback_edges(self):
        # Replay the roll trip values and the pitch excursion from 4D79FpBb.
        for axis,pos,vel,load,command in (("left_wrist_roll",.785195,.35409,1.46642,.7),
                                         ("right_wrist_roll",.825462,1.15995,1.17827,.7),
                                         ("left_wrist_pitch",.8203909676422414,0.,1.,.735),
                                         ("right_wrist_pitch",.8203909676422414,0.,1.,.735)):
            j=cfg.motors.index(axis+"_motor")
            joint=cfg.joints.index(axis+"_joint")
            self.assertEqual((cfg.motor_low[j],cfg.motor_high[j]),(-command,command))
            self.assertEqual((cfg.low[joint],cfg.high[joint]),(-command,command))
            for sign in (-1,1):
                sample=sensor.copy()
                sample[j]=sign*pos
                sample[31+j]=sign*vel
                torque=np.zeros(31)
                torque[j]=-sign*load
                edge=sample.copy()
                edge[j]=sign*np.deg2rad(50)
                self.run_frames(6,stop=6,positions={3:sample,4:edge},torques={3:torque})
                self.assertEqual(self.info["states"],5)
                self.assertEqual(self.info["wrist_warnings"][cfg.motors[j]]["samples"],2)
                self.assertEqual([w[-1] for w in self.warnings],["torque"])
                self.assertEqual(self.history[-2][7],"normal")
                with r.XSomaCheck(cfg) as pd:
                    for row in (sample,edge):
                        self.assertGreaterEqual(r.rise_loop.limits(cfg,row)["hard_margin_rad"],0.)
                        pd.check(row,q)
                outside=edge.copy()
                outside[j]+=sign*.00001
                self.assertLess(r.rise_loop.limits(cfg,outside)["hard_margin_rad"],0.)
                with self.assertRaisesRegex(ValueError,"outside hard limits"):
                    self.run_frames(5,stop=5,positions={3:outside})
                target=q.copy()
                target[joint]=sign*(command+.00001)
                with self.assertRaisesRegex(ValueError,"Joint preview"):
                    cfg.check_preview(target)

    def test_position_faults_still_latch(self):
        for j in range(31):
            for value in (cfg.hard_low[j]-.0001,cfg.hard_high[j]+.0001):
                sample=sensor.copy()
                sample[j]=value
                with self.assertRaisesRegex(ValueError,"Motor feedback fault"):
                    self.run_frames(4,stop=4,positions={2:sample})
                self.assertEqual(len(self.peer.packets),1)
                with r.XSomaCheck(cfg) as check:
                    # Ankle feedback is validated before constructing the zero-gain field.
                    exception = ValueError if j in cfg.torque_axes else RuntimeError
                    with self.assertRaisesRegex(exception,"hard limit"):
                        check.check(sample,q)
                    self.assertTrue(check.failed)

    def test_no_warning_on_other_axes(self):
        other=sensor.copy()
        for j,name in enumerate(cfg.motors):
            if name not in r.WristFeedback.names:
                other[j]=(cfg.motor_high[j]+cfg.hard_high[j])/2
        self.run_frames(4,stop=4,positions={2:other})
        self.assertEqual(self.warnings,[])

    def test_dry_run(self):
        self.run_frames(cfg.rise_ticks+1)
        self.assertEqual(len(self.peer.packets),cfg.rise_ticks+1)
        self.assertEqual(self.info["events"],[[0,"RISE"]])
        self.assertFalse(any(r.TARGET.unpack(self.peer.packets[0])[38:]))
        self.assertEqual(self.info["stop"],"disabled preview complete")

    def test_late_preview_is_traced_and_never_sent(self):
        check=cfg.check_preview
        callbacks=list(r.gc.callbacks)
        def delayed(*args):
            value=check(*args)
            if self.peer.n==4:
                r.clock.side_effect=lambda:epoch+4*20000000+21000000
            return value
        with patch.object(cfg,"check_preview",side_effect=delayed):
            with self.assertRaisesRegex(ValueError,"Feedback outside 20 ms deadline"):
                self.run_frames(12,stop=12)
        timing=self.info["timing"]
        last=timing["last"]
        self.assertEqual(last["sample"],4)
        self.assertEqual(last["validated_ns"]-last["feedback_ns"],21000000)
        self.assertEqual(last["worker_reply_ns"]-last["feedback_ns"],500000)
        self.assertEqual(timing["worst_completed"]["sample"],1)
        self.assertEqual(len(self.peer.packets),3)
        self.assertEqual(list(r.gc.callbacks),callbacks)

    def test_no_session_expiry(self):
        self.run_frames(15100,drop=15001,stop=15100)
        self.assertEqual(self.info["missing_pad_samples"],1)
        self.assertEqual(self.info["states"],15099)
        self.assertEqual(self.peer.packets[-1],r.STOP)
        self.assertEqual(self.info["stop"],"operator")
        self.assertEqual(len(self.history),1000)
        self.assertEqual(self.history[0][0],14101)

    def test_trace_preserves_rejected_sample(self):
        row=sensor.copy()
        j=cfg.motors.index("waist_roll_motor")
        row[31+j]=cfg.speed[j]+.01
        torque=np.zeros(31)
        torque[cfg.motors.index("right_wrist_roll_motor")]=-1.25
        with self.assertRaisesRegex(ValueError,"speed outside profile"):
            self.run_frames(cfg.rise_ticks+1,positions={4:row},torques={4:torque})
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"supervisor.csv"
            r.save_history(path,cfg,self.history)
            with path.open() as f:
                data=list(r.csv.DictReader(f))
        self.assertEqual(len(data),4)
        self.assertEqual(data[-1]["guard"],"critical")
        self.assertEqual(float(data[-1]["waist_roll_motor_rad_s"]),row[31+j])
        self.assertEqual(float(data[-1]["right_wrist_roll_motor_feedback_nm"]),-1.25)
        self.assertEqual(data[-1]["request_ns"],"")
        for name in cfg.joints:
            self.assertTrue(data[-2][name+"_requested_rad"])
            self.assertFalse(data[-1][name+"_requested_rad"])

    def test_invalid_preview(self):
        with self.assertRaises(ValueError):
            self.run_frames(20,bad=3)
        self.assertEqual(len(self.peer.packets),4)

    def test_disconnected_start(self):
        with self.assertRaises(ValueError):
            self.run_frames(2,drop=1)
        self.assertFalse(self.peer.packets)

    def test_launch_arguments(self):
        dry=r.command(cfg,Path("."),"test",False)
        self.assertNotIn("--policy-actuation",dry)
        self.assertNotIn("--duration",dry)
        self.assertIn("--rise-session",dry)
        self.assertNotIn("--duration",r.command(cfg,Path("."),"test",True))


if __name__=="__main__":
    cfg=r.Config(sys.argv[1])
    sensor=r.baseline(cfg,Path(sys.argv[2]))
    q=cfg.kin.joints(sensor[:31])
    epoch=1000000000
    unittest.main(argv=sys.argv[:1])
