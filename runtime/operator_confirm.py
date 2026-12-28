"""One-shot onsite confirmation for an interactive rise request."""
from array import array
import fcntl
import time

from bridge import require
from rise_preflight import neutral


def menu_button(fd):
    # Read BTN_START from the same joydev descriptor as the supervisor.
    keys = array("H", [0] * 512)
    count = bytearray(1)
    fcntl.ioctl(fd, 0x80016A12, count)
    fcntl.ioctl(fd, 0x84006A34, keys)
    mapping = keys[:count[0]]
    require(mapping.count(0x13b) == 1, "Xbox Menu mapping unavailable")
    return mapping.index(0x13b)


def confirm_onsite(xbox, deadline, *, dry_run):
    """Require a new Menu press, a continuous hold and a deliberate release."""
    fd = xbox.fd
    menu = menu_button(fd)
    initial = xbox()
    require(initial.connected and not initial.stop and neutral(xbox, initial)
            and menu in xbox.buttons and not any(xbox.buttons.values()),
            "Release all Xbox buttons and center the sticks before confirmation")
    require(time.monotonic() < deadline, "Operator confirmation expired")
    label = "INPUT TEST ONLY" if dry_run else "POWERED RISE REQUEST"
    print(f"{label}. Hold Xbox Menu for 2 seconds, then release when prompted. "
          "Keep sticks centered. Either bumper cancels.", flush=True)
    events = []
    xbox.confirm_events = events
    last = time.monotonic()
    pressed = None
    ready = False
    try:
        while True:
            time.sleep(.01)
            events.clear()
            pad = xbox()
            now = time.monotonic()
            require(now < deadline, "Operator confirmation expired")
            require(0 <= now-last <= .1 and xbox.fd == fd and pad.connected and not pad.stop,
                    "Xbox confirmation interrupted")
            last = now
            require(neutral(xbox, pad), "Xbox left neutral during confirmation")
            for kind, index, value in events:
                require(not kind & xbox.INIT, "Xbox reinitialized during confirmation")
                if kind == 2:
                    if index in xbox.STICKS:
                        require(abs(value) <= .12*32767, "Stick moved during confirmation")
                    if index == 5:
                        require(value < .60*32767, "Trigger moved during confirmation")
                else:
                    require(kind == 1 and index == menu, "Other Xbox button cancels confirmation")
            edges = [value for kind, index, value in events if kind == 1]
            require(len(edges) <= 1, "Ambiguous Xbox confirmation")
            if edges == [1] and pressed is None:
                pressed = now
            elif edges == [0] and ready and not any(xbox.buttons.values()):
                return dict(button="BTN_START", index=menu, held_s=now-pressed, dry_run=dry_run)
            else:
                require(not edges, "Xbox Menu released early or pressed again")
            require(bool(xbox.buttons[menu]) == (pressed is not None), "Xbox Menu state changed")
            if pressed is not None and not ready and now-pressed >= 2.:
                ready = True
                print("Release Xbox Menu now to confirm.", flush=True)
    finally:
        xbox.confirm_events = None
