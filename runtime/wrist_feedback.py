"""Record per-axis position telemetry and deliver supervisor alerts."""
from contextlib import contextmanager
from queue import Empty, Full, Queue
import sys
from threading import Event, Thread


class WristFeedback:
    names = ("left_wrist_pitch_motor", "left_wrist_roll_motor",
             "right_wrist_pitch_motor", "right_wrist_roll_motor")

    def __init__(self, cfg, report):
        self.axes = []
        # Keep the original report key for existing analysis tools.
        warnings = report["wrist_warnings"] = {}
        for name in self.names:
            i = cfg.motors.index(name)
            stats = warnings[name] = dict(samples=0, episodes=0, peak_excess_rad=0.,
                                          first_sample=None, last_sample=None, active=False,
                                          phase_samples={})
            self.axes.append((i, name, cfg.motor_low[i], cfg.motor_high[i],
                              cfg.hard_low[i], cfg.hard_high[i], stats))

    def observe(self, position, sample, phase="UNKNOWN"):
        for i, name, low, high, hard_low, hard_high, stats in self.axes:
            q = float(position[i])
            if not hard_low <= q <= hard_high:
                # Hard faults belong to the independent feedback guards.
                continue
            excess = max(low-q, q-high)
            if excess <= 0:
                stats["active"] = False
                continue
            stats["samples"] += 1
            phases = stats["phase_samples"]
            phases[phase] = phases.get(phase, 0) + 1
            stats["last_sample"] = sample
            stats["peak_excess_rad"] = max(stats["peak_excess_rad"], float(excess))
            if not stats["active"]:
                stats["active"] = True
                stats["episodes"] += 1
                if stats["first_sample"] is None:
                    stats["first_sample"] = sample


@contextmanager
def warning_sink(report):
    """Bound console work and keep terminal writes outside the control loop."""
    pending = Queue(maxsize=16)
    done = Event()
    report["wrist_notifications_dropped"] = 0

    def notify(event):
        try:
            pending.put_nowait(event)
        except Full:
            report["wrist_notifications_dropped"] += 1

    def log():
        while not done.is_set() or not pending.empty():
            try:
                name, sample, value, phase, kind = pending.get(timeout=.1)
            except Empty:
                continue
            try:
                if kind in ("above_rated_speed","near_speed"):
                    detail = f"{kind} speed_rad_s={value:.6f}"
                elif kind == "torque":
                    detail = f"above_rated_torque feedback_nm={value:.6f}"
                elif kind == "recovered":
                    detail = f"balance_only=cleared elapsed_ms={value:.1f} waiting_for_neutral=1"
                else:
                    detail = f"balance_only=latched elapsed_ms={value:.1f}"
                severity = "INFO" if kind == "recovered" else "WARNING"
                print(f"{severity} {name} phase={phase} sample={sample} {detail}",
                      file=sys.stderr, flush=True)
            except (OSError, ValueError):
                return

    thread = Thread(target=log, name="wrist-warnings", daemon=True)
    thread.start()
    try:
        yield notify
    finally:
        done.set()
        thread.join(timeout=.2)
