"""Hardware-free regression suite for the native runtime and read-only bridge."""
import base64
import json
from pathlib import Path
import sys
import socket
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import Config, Native
from replay import expected_targets, packet, recordings, replay
from shadow import Shadow, HEADER, order_hash, receive_only


class Checks(unittest.TestCase):
    def test_rotated_heading(self):
        report = replay(cfg, 1.23)
        print(json.dumps(report))
        self.assertEqual(report["ticks"], 3500)
        self.assertEqual(report["events"][-1], [2720, "VELOCITY"])

    def test_two_dances_and_new_history(self):
        with Native(cfg) as ctrl:
            first = []
            # Revisit the exact same stationary entry, dance and return in one session.
            indices = list(range(3500)) + list(range(1300, 2800))
            for t, i in enumerate(indices):
                out = ctrl.step(packet(z, i, seq=t))
                # The completed count survives walking until the next dance begins.
                expected = 960 if t >= 3500 and i < 1650 else z["frame"][i]
                self.assertEqual(out.frame, expected)
                if i in (cfg.transfer_tick, 2610):
                    h = np.asarray(out.observation)
                    self.assertTrue(np.all(h[620:930] == 0))
                    self.assertTrue(np.all(h[990:993] == 0))
                    self.assertTrue(np.all(h[:310].reshape(10,31) == h[:31]))
                if i == 1650:
                    h = np.asarray(out.observation).reshape(10,105)
                    self.assertTrue(np.all(h == h[0]))
                    self.assertTrue(np.all(h[:,68:99] == 0))
                if 1650 <= i < 2610:
                    self.assertEqual(out.model_frame, i-1650)
                    if t < 3500:
                        first.append(list(out.raw))
                    else:
                        self.assertEqual(first[i-1650], list(out.raw))
            self.assertEqual(out.mode, 2)

    def test_inner_feedback(self):
        with Native(cfg) as ctrl:
            for i in range(3500):
                s = packet(z, i)
                out = ctrl.step(s)
                for step in range(1,10):
                    inner = ctrl.inner(s.sensor, (10*i+step)/500)
                    self.assertEqual(list(inner.limited), list(out.limited))
                    self.assertTrue(np.all(abs(np.asarray(inner.limited)) <= cfg.caps))
            with self.assertRaisesRegex(RuntimeError, "sequence"):
                ctrl.inner(s.sensor, 70)

    def test_inner_changes_with_feedback(self):
        with Native(cfg) as ctrl:
            s = packet(z, 0)
            out = ctrl.step(s)
            s.sensor[0] += .001
            inner = ctrl.inner(s.sensor, .002)
            self.assertNotEqual(out.torque[0], inner.torque[0])
            with self.assertRaisesRegex(RuntimeError, "clock"):
                ctrl.inner(s.sensor, .006)

    def test_fault_latching(self):
        for key, value in (("healthy", 0), ("stop", 1), ("sequence", 1), ("supine", 0),
                           ("stamp", float("nan")), ("forward", 1.1), ("upright", 2),
                           ("sensor", 0), ("waist", 0), ("applied", np.inf)):
            with self.subTest(field=key), Native(cfg) as ctrl:
                s = packet(z, 0)
                if key in ("sensor","waist","applied"):
                    getattr(s, key)[-1] = value
                else:
                    setattr(s, key, value)
                with self.assertRaises((ValueError, RuntimeError)):
                    ctrl.step(s)
                with self.assertRaisesRegex(RuntimeError, "latched"):
                    ctrl.step(packet(z, 0))
        with Native(cfg) as ctrl:
            ctrl.step(packet(z, 0))
            s = packet(z, 1)
            s.stamp = .021
            with self.assertRaisesRegex(RuntimeError, "clock"):
                ctrl.step(s)

    def test_trigger_and_disconnect(self):
        with Native(cfg) as ctrl:
            for i in range(632):
                ctrl.step(packet(z, i))
            for j, pad in enumerate([Pad(lt=True), Pad((.8,.5,-.9),lt=True), Pad(connected=False),
                                     Pad(lt=True), Pad(), Pad(lt=True)]):
                out = ctrl.step(packet(z, 632, pad, 632+j))
                self.assertEqual(out.armed, j in (0,1,5))
                if j == 1:
                    np.testing.assert_allclose(out.command, [.002,.002,-.004])
                if j >= 2:
                    self.assertFalse(any(out.command))

    def test_shadow_rejects_unsafe_start(self):
        # The v2 recording starts beyond the left shoulder hard limit.
        # Test that rejection independently of the synthetic wrist cases.
        if cfg.v2:
            data, now = record(0, source=0)
            j = cfg.motors.index("left_shoulder_yaw_motor")
            self.assertFalse(cfg.hard_low[j] <= z["sensor"][0,j] <= cfg.hard_high[j])
            with Native(cfg) as ctrl, self.assertRaisesRegex(ValueError, "hard limits"):
                Shadow(cfg,ctrl).update(data,lambda:now)
        for side in ("left","right"):
            for axis,command in (("pitch",.735),("roll",.700)):
                j=cfg.motors.index(f"{side}_wrist_{axis}_motor")
                self.assertEqual((cfg.motor_low[j],cfg.motor_high[j]),(-command,command))
                for sign,limit in ((-1,cfg.hard_low[j]),(1,cfg.hard_high[j])):
                    self.assertAlmostEqual(limit,sign*np.deg2rad(50),places=13)
                    data,now=record(0)
                    raw=bytearray(base64.b64decode(data["state_b64"]))
                    q=np.frombuffer(raw,dtype="<f8",offset=HEADER.size,count=31)
                    self.assertTrue(np.all((cfg.hard_low<=q)&(q<=cfg.hard_high)))
                    q[j]=limit+sign*.0001
                    data["state_b64"]=base64.b64encode(raw).decode()
                    with self.subTest(side=side,axis=axis,sign=sign), Native(cfg) as ctrl:
                        with self.assertRaisesRegex(ValueError,"hard limits"):
                            Shadow(cfg,ctrl).update(data,lambda:now)

    def test_balance_only_brakes_recovers_and_requires_fresh_input(self):
        with Native(cfg, standing=True) as ctrl:
            stream = Shadow(cfg, ctrl)
            j = cfg.motors.index("left_wrist_yaw_motor")

            def step(pad, warning=False):
                data, now = record(stream.seq, source=461)
                data["pad"] = vars(pad)
                raw = bytearray(base64.b64decode(data["state_b64"]))
                raw[4:6] = (2).to_bytes(2, "little")
                torque = np.zeros(31,dtype="<f8")
                if warning:
                    torque[j] = -1.1 * cfg.rated_torque[j]
                data["state_b64"] = base64.b64encode(raw+torque.tobytes()).decode()
                return stream.update(data, lambda: now)

            for _ in range(180):
                out = step(Pad())
            self.assertEqual(out["mode"], "VELOCITY")
            step(Pad(lt=True))
            move = Pad((.9, .4, -.5), lt=True)
            for _ in range(20):
                out = step(move)
            self.assertTrue(all(out["command"]))
            for _ in range(5):
                out = step(move, True)
                self.assertEqual(out["guard_level"], "warning")
            before = np.abs(out["command"])
            out = step(move, True)
            self.assertEqual(out["guard_level"], "balance_only")
            braking = np.abs(out["command"])
            self.assertTrue(np.all((braking > 0) & (braking < before)))
            for _ in range(100):
                out = step(move)
                self.assertTrue(np.all(np.abs(out["command"]) <= braking))
                braking = np.abs(out["command"])
            for pad in [move, Pad(lt=True), Pad((.8,0.,0.))]+[Pad(a=True)]*110:
                out = step(pad)
                self.assertEqual(out["mode"], "VELOCITY")
                self.assertEqual(out["guard_level"], "normal")
                self.assertTrue(out["rearm_required"])
                self.assertFalse(any(out["command"]))
            self.assertFalse(step(Pad())["rearm_required"])
            step(Pad(lt=True))
            self.assertTrue(all(step(move)["command"]))
            for _ in range(30):
                step(Pad())
            for _ in range(102):
                out = step(Pad(a=True))
            self.assertEqual(out["mode"], "DANCE")
            with self.assertRaisesRegex(ValueError, "operator stop"):
                step(Pad(stop=True))
            with self.assertRaisesRegex(ValueError, "latched"):
                step(Pad())

    def test_standing_shadow(self):
        from motion_controller.core import Controller, Models
        ref = Controller(Models(cfg.bundle))
        expected_walk = expected_targets(cfg, z)
        with Native(cfg, standing=True) as ctrl:
            stream = Shadow(cfg, ctrl)
            errors = []
            begin = cfg.transfer_tick - 20
            for i in range(begin, 3500):
                data, now = record(i-begin, source=i)
                out = stream.update(data, lambda: now)
                if i < cfg.transfer_tick:
                    self.assertEqual(out["mode"], "STANDING_CHECK")
                    self.assertIsNone(out["preview_target"])
                else:
                    self.assertEqual(out["mode"], z["mode"][i])
                    self.assertEqual(out["frame"], z["frame"][i])
                    ref.mode = z["mode"][i]
                    inner = ref.inner(expected_walk[i],z["qpos"][i,7:],z["qvel"][i,6:])
                    expected = np.clip(inner,cfg.low,cfg.high)
                    errors.append(float(np.max(abs(expected-out["preview_target"]))))
            self.assertLessEqual(max(errors), .005)
            print(json.dumps(dict(standing_shadow_ticks=len(errors), max_target_error_rad=max(errors))))
        with Native(cfg, standing=True) as ctrl:
            with self.assertRaisesRegex(RuntimeError, "neutral pad"):
                ctrl.step(packet(z, 461, Pad(lt=True), 0))

    def test_readonly_socket(self):
        with tempfile.TemporaryDirectory() as tmp, socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as server:
            path = tmp + "/state.sock"
            server.bind(path)
            server.listen(1)
            with receive_only(path) as peer, server.accept()[0] as sender:
                sender.settimeout(.1)
                self.assertEqual(sender.recv(1), b"")
                data, _ = record(0)
                frame = base64.b64decode(data["state_b64"])
                sender.sendall(frame)
                self.assertEqual(peer.recv(529), frame)
                with self.assertRaises(OSError):
                    peer.send(b"no reverse traffic")

    def test_preview_envelope(self):
        if not cfg.kin.geometry:
            self.assertGreaterEqual(cfg.minimum_hard_margin,.05-1e-12)
        for row in cfg.forward:
            for q in (np.where(row>=0,cfg.high,cfg.low),np.where(row>=0,cfg.low,cfg.high)):
                x=cfg.kin.motors(q)
                fields=cfg.check_preview(q,np.zeros(31))
                self.assertTrue(np.all(fields[cfg.torque_axes]==0))
                if np.any((x<cfg.motor_low-1e-12)|(x>cfg.motor_high+1e-12)):
                    with self.assertRaisesRegex(ValueError,"Motor preview"):
                        cfg.check_preview(q)
                else:
                    cfg.check_preview(q)
        for bad in (cfg.high+.001, cfg.low-.001, np.full(31,np.nan)):
            with self.assertRaisesRegex(ValueError,"Joint preview"):
                cfg.check_preview(bad)
        with patch.object(cfg,"zero",cfg.zero+100):
            with self.assertRaisesRegex(ValueError,"Motor preview"):
                cfg.check_preview(np.zeros(31))

    def test_torque_preview(self):
        q=np.zeros(31)
        for i in cfg.torque_axes:
            for edge,soft,d in ((cfg.hard_low,cfg.motor_low,-1),(cfg.hard_high,cfg.motor_high,1)):
                x=np.zeros(31)
                x[i]=edge[i]
                self.assertEqual(cfg.check_preview(q,x)[i],soft[i])
                self.assertEqual(x[i],edge[i])
                for invalid in (np.nextafter(edge[i],d*np.inf),np.nan):
                    x[i]=invalid
                    with self.assertRaisesRegex(ValueError,"Ankle feedback"):
                        cfg.check_preview(q,x)
        with patch.object(cfg,"zero",cfg.zero+np.eye(31)[0]*100):
            with self.assertRaisesRegex(ValueError,"Motor preview"):
                cfg.check_preview(q,np.zeros(31))

    def test_bounded_rise_preview(self):
        with Native(cfg) as ctrl:
            for i in range(1 if cfg.v2 else 220):
                result = ctrl.step(packet(z,i))
            if cfg.v2:
                j = cfg.joints.index("right_ankle_roll_joint")
                self.assertFalse(cfg.low[j] <= result.inner[j] <= cfg.high[j])
                self.assertAlmostEqual(result.bounded[j],np.clip(result.inner[j],cfg.low[j],cfg.high[j]))
            else:
                self.assertGreater(result.target[17],cfg.high[17])
                self.assertAlmostEqual(result.bounded[17],cfg.high[17])
            event, now = record(0)
            with patch.object(ctrl, "step", return_value=result):
                preview = Shadow(cfg,ctrl).update(event,lambda:now)
            self.assertEqual(preview["preview_target"],list(result.bounded))
            cfg.check_preview(preview["preview_target"])

    def test_motor_preview_fault_latches(self):
        for inner in (False,True):
            with Native(cfg) as ctrl:
                s = packet(z,0)
                if inner:
                    ctrl.step(s)
                with patch.object(cfg,"zero",cfg.zero+100):
                    with self.assertRaisesRegex(ValueError,"Motor preview"):
                        ctrl.inner(s.sensor,.002) if inner else ctrl.step(s)
                with self.assertRaisesRegex(RuntimeError,"latched"):
                    ctrl.step(s)

    def test_shadow(self):
        with Native(cfg) as ctrl:
            stream = Shadow(cfg, ctrl)
            # Exercise transport only, with synthetic neutral encoders at entry.
            for i in range(15):
                data, now = record(i, neutral=True)
                r = stream.update(data, lambda: now)
                self.assertEqual(r["mode"], "RISE")
                self.assertEqual(r["frame"], 0)
                self.assertFalse(r["motor_io"])

    def test_bad_shadow_packets(self):
        for failure in ("wrong_order", "gap", "late", "old_imu", "future", "unhealthy",
                        "short", "stop", "disconnect", "inference_timeout"):
            with self.subTest(failure=failure), Native(cfg) as ctrl:
                data, now = record(0, failure=="wrong_order")
                if failure == "gap": data["seq"] = 4
                if failure == "late": now += 21_000_000
                if failure == "old_imu": data["estimate_ns"] -= 25_000_000
                if failure == "future": data["estimate_ns"] = now+1
                if failure == "unhealthy": data["healthy"] = False
                if failure == "short": data["state_b64"] = ""
                if failure == "stop": data["pad"]["stop"] = True
                if failure == "disconnect": data["pad"]["connected"] = False
                clock = iter([now, now+(21_000_000 if failure=="inference_timeout" else 0)])
                stream = Shadow(cfg, ctrl)
                with self.assertRaises((ValueError, RuntimeError)):
                    stream.update(data, lambda: next(clock))
                with self.assertRaisesRegex(ValueError, "latched"):
                    stream.update(data, lambda: now)

    def test_persistent_session(self):
        with Native(cfg, standing=True) as ctrl:
            for i in range(18001):
                # Continue the same session across all former trial endpoints.
                pad = Pad(axes=(.5,0,0) if i>201 else (0,0,0), lt=i>=200)
                out = ctrl.step(packet(z, 631, pad, i))
                if i >= 14999:
                    self.assertEqual(out.mode, 2)
                    self.assertTrue(out.armed)
                    self.assertGreater(out.command[0], .25)
            for i in range(18001, 18201):
                out = ctrl.step(packet(z, 631, Pad(), i))
            self.assertEqual(out.mode, 2)
            self.assertFalse(any(out.command))
            with self.assertRaisesRegex(RuntimeError, "operator stop"):
                ctrl.step(packet(z, 631, Pad(stop=True), 18201))

    def test_virtual_xbox(self):
        from xbox import Xbox
        from struct import pack
        xbox = Xbox("mock")
        xbox.fd, xbox.ids, xbox.axes, xbox.buttons, xbox.lt = 123, [0,4,5], {}, {}, False
        def read(events):
            queue = [pack("=IhBB", 0, value, kind, idx) for kind, idx, value in events]
            with patch("xbox.os.read", side_effect=queue+[BlockingIOError()]):
                return xbox()
        with patch("xbox.fcntl.ioctl"), patch("xbox.time.monotonic_ns") as clock:
            clock.return_value = 1_000_000_000
            initial = read([(2,0,0),(2,1,0),(2,2,0),(2,5,-32767),(1,0,0),(1,4,0),(1,5,0)])
            self.assertTrue(initial.connected)
            self.assertFalse(initial.lt or initial.stop)
            pad = read([(2,5,32767),(2,1,-32767),(1,0,1),(1,4,1),(1,5,1)])
            self.assertTrue(pad.a and pad.lt and not pad.stop)
            self.assertEqual(pad.axes[0], 1.)
            # A stale gap cannot count toward the hold.
            clock.return_value += 1_200_000_000
            self.assertFalse(read([]).stop)
            for _ in range(49):
                clock.return_value += 20_000_000
                self.assertFalse(read([]).stop)
            clock.return_value += 20_000_000
            self.assertFalse(read([(1,4,0),(1,4,1)]).stop)
            for _ in range(49):
                clock.return_value += 20_000_000
                self.assertFalse(read([]).stop)
            clock.return_value += 19_999_999
            self.assertFalse(read([]).stop)
            clock.return_value += 1
            self.assertTrue(read([]).stop)
            self.assertTrue(read([(1,4,0)]).stop)


def record(seq, wrong_order=False, source=None, neutral=False):
    from motion_controller.scenario import scripted
    i = seq if source is None else source
    t = 1_000_000_000 + seq*20_000_000
    hdr = HEADER.pack(b"SPRT",1,1,seq+1,t,order_hash(cfg.motors)+int(wrong_order))
    state = z["sensor"][i,:62]
    if neutral or (source is None and seq == 0):
        state = np.r_[cfg.kin.motors(np.zeros(31)), np.zeros(31)]
    data = base64.b64encode(hdr + state.astype("<f8").tobytes()).decode()
    flags = z["flags"][i]
    return dict(seq=seq, state_b64=data, estimate_ns=t, healthy=True, imu_p0=z["sensor"][i,62:].tolist(),
                applied=z["applied"][i].tolist(), waist=z["waist"][i].tolist(), supine=bool(flags[0]),
                upright=bool(flags[1]), stationary=bool(flags[2]), hip_heel=flags[3], hip_elbow=flags[4],
                pad=vars(scripted(i))), t+1_000_000


if __name__ == "__main__":
    cfg = Config(sys.argv.pop(1))
    from motion_controller.core import Pad
    z = recordings(cfg)
    unittest.main(verbosity=2)
