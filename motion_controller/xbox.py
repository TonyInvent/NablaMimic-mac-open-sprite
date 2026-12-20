"""Read a Linux Xbox joystick using the Jetson 253 stick/trigger profile."""

from array import array
import fcntl
import os
import struct
import time
from .core import Pad


class Xbox:
    def __init__(self, path):
        self.path = path
        self.fd = None
        self.next_open = 0
        self.combo = None
        self.bumper_ready = False

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
        self.fd = None
        self.combo = None
        self.bumper_ready = False

    def open(self):
        self.fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        keys = array("H", [0] * 512)
        count = bytearray(1)
        fcntl.ioctl(self.fd, 0x80016A12, count)
        fcntl.ioctl(self.fd, 0x84006A34, keys)
        mapping = keys[: count[0]]
        # BTN_SOUTH, BTN_TL, BTN_TR. Reject unknown layouts.
        self.ids = [mapping.index(k) for k in (0x130, 0x136, 0x137)]
        self.buttons = {}
        self.axes = {}
        self.lt = False

    def __call__(self):
        now = time.monotonic()
        try:
            if self.fd is None:
                if now < self.next_open:
                    return Pad(connected=False)
                self.open()
            for _ in range(256):
                try:
                    event = os.read(self.fd, 8)
                except BlockingIOError:
                    break
                if len(event) != 8:
                    raise OSError("Disconnected")
                _, value, kind, index = struct.unpack("=IhBB", event)
                if kind & 2:
                    self.axes[index] = max(-1.0, min(1.0, value / 32767.0))
                if kind & 1:
                    self.buttons[index] = bool(value)
            else:
                raise OSError("Stale joystick backlog")
            fcntl.ioctl(self.fd, 0x80046A01, bytearray(4))
        except OSError:
            self.close()
            self.next_open = now + 0.5
            return Pad(connected=False)
        if not all(j in self.axes for j in (0, 1, 2, 5)) or not all(j in self.buttons for j in self.ids):
            return Pad(connected=False)
        a, lb, rb = (self.buttons[j] for j in self.ids)
        if not lb and not rb:
            self.bumper_ready = True
        if self.bumper_ready and lb and rb:
            if self.combo is None:
                self.combo = now
        else:
            self.combo = None
        lt = self.axes[5]
        if lt > 0.90:
            self.lt = True
        elif lt < 0.60:
            self.lt = False
        return Pad(
            tuple(-self.axes[j] for j in (1, 0, 2)),
            self.lt,
            a,
            True,
            self.combo is not None and now - self.combo >= 3.0,
        )
