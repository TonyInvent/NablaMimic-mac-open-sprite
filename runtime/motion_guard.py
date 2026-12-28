"""Supervise operator requests and bound accelerating waist roll targets."""
from collections import deque
from dataclasses import replace
from queue import Full

import numpy as np

from wrist_feedback import WristFeedback


class WaistRollGuard:
    """Use signed velocity and the training PD gains on the direct waist roll axis."""
    rated = 40 * 2 * np.pi / 60
    # Preserve the existing target correction independently of the feedback cutoff.
    full_reduction = 2 * np.pi
    begin = .80 * full_reduction

    def __init__(self, cfg):
        self.motor = i = cfg.motors.index("waist_roll_motor")
        self.joint = j = cfg.joints.index("waist_roll_joint")
        if (cfg.forward[i,j]!=1 or cfg.zero[i]!=0 or np.count_nonzero(cfg.forward[i])!=1
                or np.count_nonzero(cfg.forward[:,j])!=1 or not np.isfinite(cfg.speed[i])
                or abs(cfg.speed[i]-70*2*np.pi/60)>1e-9):
            raise ValueError("Unexpected waist roll transmission or speed profile")
        self.limit = float(cfg.speed[i])
        self.ratio = float(cfg.p["kd"][j]/cfg.p["kp"][j])
        self.low, self.high = cfg.low[j], cfg.high[j]
        self.adjustments = 0
        self.previous = None

    def apply(self, sensor, target, mode):
        """Reduce only the accelerating part of a rise command, never the braking part."""
        v = float(sensor[31+self.motor])
        if not np.isfinite(v) or abs(v)>self.limit:
            raise ValueError("Waist roll feedback outside speed profile")
        previous=self.previous
        self.previous=v if mode=="RISE" else None
        if mode!="RISE" or v==0:
            return target
        # Predict one 50 Hz period ahead. Only acceleration along the measured
        # motion can advance intervention. A reversal alone cannot command torque.
        projected=v if previous is None else v+(v-previous)
        demand=max(abs(v), projected if v>0 else -projected)
        if demand<=self.begin:
            return target
        center = sensor[self.motor]+self.ratio*v
        delta = target[self.joint]-center
        if v*delta<=0:
            return target
        fraction = min(1.,(demand-self.begin)/(self.full_reduction-self.begin))
        target[self.joint] = np.clip(target[self.joint]-fraction*delta,self.low,self.high)
        self.adjustments += 1
        return target


class MotionGuard:
    # These are warning and input-inhibition settings, not actuator limits.
    persist_ns = 100_000_000
    recovery_ns = 1_000_000_000

    def __init__(self, cfg, report, notify=None, *, require_torque=False):
        self.cfg = cfg
        self.wrist = WristFeedback(cfg, report)
        self.require_torque = require_torque
        self.status_axes = frozenset(WristFeedback.names if cfg.v2 else ())
        self.torque_axes = []
        loads = report["wrist_load"] = {}
        for name in WristFeedback.names + ("left_wrist_yaw_motor","right_wrist_yaw_motor"):
            i = cfg.motors.index(name)
            rated = float(cfg.rated_torque[i])
            if not np.isfinite(rated) or rated <= 0:
                raise ValueError("Invalid wrist rated torque")
            stats = loads[name] = dict(rated_nm=rated, peak_abs_nm=0., samples=0,
                                       feedback_torque_observe_only=name in self.status_axes,
                                       above_rated=0, episodes=0, active=False)
            self.torque_axes.append((i,name,rated,stats))
        self.waist = cfg.motors.index("waist_roll_motor")
        self.waist_guard = WaistRollGuard(cfg)
        self.threshold = self.waist_guard.begin
        self.start = {}
        self.stable_since = None
        self.previous_stable = None
        self.notify = notify
        self.events = deque(maxlen=32)
        self.status = report["motion_guard"] = dict(
            level="normal", balance_only=False, first_restriction=None,
            recoveries=0, last_recovery=None, rearm_required=False,
            fault=None, warning_samples=0, waist_warning_samples=0, wrist_source=None,
            peak_waist_rad_s=0., waist_above_rated_samples=0, notification_errors=0, changes=0)
        self.above_rated = False

    def transition(self, level, sample, phase, axis=None):
        status = self.status
        if level != status["level"]:
            status["level"] = level
            status["changes"] += 1
            self.events.append(dict(level=level, sample=sample, phase=phase, axis=axis))

    def stop(self, sample, phase, reason, axis=None, value=None):
        if self.status["level"] in ("critical", "operator_stop"):
            return
        level = "operator_stop" if reason == "operator" else "critical"
        self.transition(level, sample, phase, axis)
        self.status["fault"] = dict(reason=reason, axis=axis, value=value,
                                    sample=sample, phase=phase)

    def observe(self, sensor, sample, stamp_ns, phase, *, torque=None):
        """Accept an ordered 50 Hz feedback snapshot after freshness checks."""
        cfg, status = self.cfg, self.status
        if status["level"] in ("critical", "operator_stop"):
            raise ValueError("Motor feedback fault latched")
        source = "feedback_nm" if torque is not None else "unavailable"
        if ((torque is None and self.require_torque) or status["wrist_source"] not in (None,source)
                or (torque is not None and (torque.shape != (31,) or not np.isfinite(torque).all()))):
            self.stop(sample, phase, "invalid torque feedback")
            raise ValueError("Motor feedback fault: invalid torque feedback")
        status["wrist_source"] = source
        q, v = sensor[:31], sensor[31:62]
        if not np.isfinite(sensor).all():
            self.stop(sample, phase, "nonfinite")
            raise ValueError("Motor feedback fault: nonfinite")
        for mask, values, reason in (
            ((q < cfg.hard_low) | (q > cfg.hard_high), q, "outside hard limits"),
            (abs(v) > cfg.speed, v, "speed outside profile"),
        ):
            if mask.any():
                j = int(mask.argmax())
                self.stop(sample, phase, reason, cfg.motors[j], float(values[j]))
                raise ValueError(f"Motor feedback fault: {cfg.motors[j]} {reason}")

        self.wrist.observe(q, sample, phase)
        speed = abs(float(v[self.waist]))
        status["peak_waist_rad_s"] = max(status["peak_waist_rad_s"], speed)
        waist = cfg.motors[self.waist]
        if speed > WaistRollGuard.rated:
            status["waist_above_rated_samples"] += 1
            if not self.above_rated and speed < self.threshold:
                self.alarm(waist,sample,phase,"above_rated_speed",speed)
        self.above_rated = speed > WaistRollGuard.rated
        active = []
        load_warning = False
        if torque is not None:
            # Keep angle excursions in the diagnostics. Classify load using signed drive feedback.
            for j,name,rated,stats in self.torque_axes:
                value = float(torque[j])
                stats["samples"] += 1
                stats["peak_abs_nm"] = max(stats["peak_abs_nm"],abs(value))
                if abs(value) > rated:
                    load_warning = True
                    # V2 pitch and roll rely on the drive status check in the CAN reader.
                    if name not in self.status_axes:
                        active.append(name)
                    stats["above_rated"] += 1
                    if not stats["active"]:
                        stats["episodes"] += 1
                        self.alarm(name, sample, phase, "torque", value)
                stats["active"] = abs(value) > rated
        if speed >= self.threshold:
            status["waist_warning_samples"] += 1
            active.append(waist)
        if active or load_warning:
            status["warning_samples"] += 1
        for name in tuple(self.start):
            if name not in active:
                del self.start[name]
        for name in active:
            if name == waist and name not in self.start:
                self.alarm(name, sample, phase, "near_speed", speed)
            since = self.start.setdefault(name, stamp_ns)
            if not status["balance_only"] and stamp_ns - since >= self.persist_ns:
                status["balance_only"] = True
                if status["first_restriction"] is None:
                    status["first_restriction"] = dict(axis=name, sample=sample, phase=phase,
                                                       elapsed_ms=(stamp_ns-since)/1e6)
                self.transition("balance_only", sample, phase, name)
                self.alarm(name, sample, phase, "balance_only", (stamp_ns-since)/1e6)
        if not status["balance_only"]:
            self.transition("warning" if active else "normal", sample, phase,
                            active[0] if active else None)

    def finish_frame(self, sample, stamp_ns, phase, settled, raw_pad):
        """Use the accepted actor result and the unfiltered operator input."""
        status = self.status
        if status["level"] in ("critical", "operator_stop"):
            return
        if not (status["balance_only"] or status["rearm_required"]):
            return
        if (self.start or phase != "VELOCITY" or not settled or
                not raw_pad.connected or raw_pad.stop):
            self.stable_since = self.previous_stable = None
            return
        if status["balance_only"]:
            previous = self.previous_stable
            if (previous is None or sample != previous[0]+1 or
                    not 10_000_000 <= stamp_ns-previous[1] <= 30_000_000):
                self.stable_since = stamp_ns
            self.previous_stable = (sample, stamp_ns)
            elapsed = stamp_ns-self.stable_since
            if elapsed < self.recovery_ns:
                return
            status["balance_only"] = False
            status["rearm_required"] = True
            status["recoveries"] += 1
            status["last_recovery"] = dict(sample=sample, phase=phase, elapsed_ms=elapsed/1e6)
            self.stable_since = self.previous_stable = None
            self.transition("normal", sample, phase)
            self.alarm("motion", sample, phase, "recovered", elapsed/1e6)
            return
        # Release only after a fresh, real neutral sample. Filtered zeros never qualify.
        if not raw_pad.lt and not raw_pad.a and max(map(abs, raw_pad.axes)) <= .12:
            status["rearm_required"] = False

    def alarm(self, name, sample, phase, kind, value):
        if self.notify:
            try:
                self.notify((name, sample, value, phase, kind))
            except (OSError, ValueError, Full):
                self.status["notification_errors"] += 1

    def requests(self, pad):
        """Release LT and A. The existing Xbox controller ramps commands to zero."""
        if self.status["level"] in ("critical", "operator_stop"):
            raise ValueError("Stop latched")
        if self.status["balance_only"] or self.status["rearm_required"]:
            return replace(pad, axes=(0., 0., 0.), lt=False, a=False)
        return pad
