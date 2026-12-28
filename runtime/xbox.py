"""Read the pinned Xbox mapping and latch a continuous one-second bumper hold."""
import fcntl
import os
import struct
import time

from motion_controller.core import Pad
from motion_controller.xbox import Xbox as ReleaseXbox


class Xbox(ReleaseXbox):
    HOLD_NS = 1_000_000_000
    GAP_NS = 100_000_000
    INIT = 0x80
    STICKS = (0, 1, 2, 3)

    def __init__(self, path):
        super().__init__(path)
        self.last_ns = None
        self.stopped = False
        self.initial_sticks = {}
        self.pending_axes = set()
        self.confirm_events = None

    def close(self):
        super().close()
        self.initial_sticks.clear()
        self.pending_axes.clear()
        self.last_ns = None

    def _axis(self, kind, index, value):
        self.axes[index] = max(-1., min(1., value / 32767.))
        if index not in self.STICKS:
            return
        if kind & self.INIT:
            self.initial_sticks[index] = value
            if all(self.initial_sticks.get(i, 0) <= -32767 for i in self.STICKS):
                # joydev can synthesize four minima before the first BLE report.
                # No offset calibration or substitution of centered values.
                self.pending_axes = set(self.STICKS)
        else:
            self.pending_axes.discard(index)

    def __call__(self):
        if self.stopped:
            return Pad(stop=True)
        now = time.monotonic_ns()
        if self.last_ns is not None and not 0 <= now-self.last_ns <= self.GAP_NS:
            self.combo = None
        self.last_ns = now
        try:
            if self.fd is None:
                self.open()
            for _ in range(256):
                try:
                    event = os.read(self.fd, 8)
                except BlockingIOError:
                    break
                if len(event) != 8:
                    raise OSError("Xbox disconnected")
                _, value, kind, index = struct.unpack("=IhBB", event)
                if self.confirm_events is not None:
                    self.confirm_events.append((kind,index,value))
                if kind & 2:
                    self._axis(kind, index, value)
                elif kind & 1:
                    self.buttons[index] = bool(value)
                    # Even a release and re-press within one poll breaks the hold.
                    if index in self.ids[1:] and not value:
                        self.combo = None
            else:
                raise OSError("Xbox backlog")
            fcntl.ioctl(self.fd, 0x80046A01, bytearray(4))
        except OSError:
            self.close()
            return Pad(connected=False)
        if self.pending_axes or not all(i in self.buttons for i in self.ids) or not all(i in self.axes for i in (0,1,2,5)):
            self.combo = None
            return Pad(connected=False)
        a, lb, rb = (self.buttons[i] for i in self.ids)
        if not lb and not rb:
            self.bumper_ready = True
        if self.bumper_ready and lb and rb:
            if self.combo is None:
                self.combo = now
            self.stopped = now-self.combo >= self.HOLD_NS
        else:
            self.combo = None
        if self.axes[5] > .90:
            self.lt = True
        elif self.axes[5] < .60:
            self.lt = False
        return Pad(tuple(-self.axes[i] for i in (1,0,2)), self.lt, a, True, self.stopped)
