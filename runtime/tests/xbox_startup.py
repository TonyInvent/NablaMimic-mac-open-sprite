"""Exercise Linux joydev startup on synthetic events, without CAN or a joystick."""
from contextlib import redirect_stderr
import io
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bridge import Config
from rise_preflight import read_neutral, wait_for_xbox
from operator_confirm import confirm_onsite


def sticks(values, init=False):
    return [(0x82 if init else 2, i, v) for i,v in enumerate(values)]


def initial(value):
    return sticks([value]*4, True)+[(0x82,5,-32767)]+[(0x81,i,0) for i in (0,6,7)]


class Startup(unittest.TestCase):
    def setUp(self):
        from xbox import Xbox
        self.x = Xbox("mock")
        self.x.fd, self.x.ids = 100, [0,6,7]
        self.x.axes, self.x.buttons, self.x.lt = {}, {}, False
        self.now = 0.
        self.events = {}
        self.queue = []
        self.poll = 0
        self.output = io.StringIO()
        for ctx in (redirect_stderr(self.output), patch("xbox.fcntl.ioctl"),
                    patch("xbox.os.read",self.read),patch("xbox.os.close"),
                    patch("xbox.time.monotonic_ns",lambda:int(self.now*1e9)),
                    patch("rise_preflight.time.monotonic",lambda:self.now),
                    patch("rise_preflight.time.sleep",self.advance)):
            ctx.__enter__()
            self.addCleanup(ctx.__exit__,None,None,None)

    def advance(self, seconds):
        self.now += seconds
        self.poll += 1
        self.queue.extend(self.events.get(self.poll,[]))

    def read(self, fd, size):
        if not self.queue:
            raise BlockingIOError
        event = self.queue.pop(0)
        if event is None:
            raise OSError("Disconnected")
        return struct.pack("=IhBB",0,event[2],event[0],event[1])

    def test_initial_neutral_no_gesture(self):
        self.queue=initial(0)
        self.assertEqual(wait_for_xbox(self.x).shape,(100,3))
        self.assertEqual(self.poll,99)
        self.assertFalse(self.output.getvalue())

    def gesture(self,events,held=0,limit=3.):
        self.queue=initial(0)+[(0x81,11,held)]
        self.events=events
        with patch("operator_confirm.menu_button",return_value=11):
            return confirm_onsite(self.x,limit,dry_run=True)

    def test_menu_press_hold_release(self):
        result=self.gesture({4:[(1,11,1)],210:[(1,11,0)]})
        self.assertTrue(result["dry_run"])
        self.assertGreaterEqual(result["held_s"],2)
        self.assertIsNone(self.x.confirm_events)

    def test_preheld_menu_rejected(self):
        with self.assertRaisesRegex(ValueError,"Release all"):
            self.gesture({},held=1)

    def test_early_release_rejected(self):
        with self.assertRaisesRegex(ValueError,"released early"):
            self.gesture({1:[(1,11,1)],90:[(1,11,0)]})

    def test_menu_no_release_expires(self):
        with self.assertRaisesRegex(ValueError,"expired"):
            self.gesture({1:[(1,11,1)]})

    def test_menu_disconnect_rejected(self):
        with self.assertRaisesRegex(ValueError,"interrupted"):
            self.gesture({1:[(1,11,1)],15:[None]})

    def test_menu_reinit_rejected(self):
        with self.assertRaisesRegex(ValueError,"reinitialized"):
            self.gesture({1:[(0x81,11,1)]})

    def test_menu_transient_bumper_rejected(self):
        with self.assertRaisesRegex(ValueError,"cancels"):
            self.gesture({1:[(1,11,1)],8:[(1,6,1),(1,6,0)]})

    def test_menu_release_repress_rejected(self):
        with self.assertRaisesRegex(ValueError,"Ambiguous"):
            self.gesture({1:[(1,11,1)],210:[(1,11,0),(1,11,1)]})

    def test_menu_stick_motion_rejected(self):
        with self.assertRaisesRegex(ValueError,"Stick moved"):
            self.gesture({1:[(1,11,1)],80:[(2,3,31000),(2,3,0)]})

    def test_sentinel_then_partial_then_center(self):
        self.queue=initial(-32767)
        self.assertFalse(self.x().connected)
        self.events={1:sticks([0,0,0]),5:[(2,3,0)]}
        self.assertFalse(wait_for_xbox(self.x).any())
        self.assertEqual(self.poll,104)
        self.assertIn("fresh Xbox",self.output.getvalue())

    def test_stale_minima_and_button_alone(self):
        self.queue=initial(-32767)
        self.events={1:[(1,0,1),(1,0,0)]}
        with self.assertRaisesRegex(ValueError,"missing fresh"):
            wait_for_xbox(self.x,timeout=.10)
        self.assertFalse(self.x().connected)

    def test_held_stick_after_report(self):
        self.queue=initial(-32767)
        self.events={1:sticks([0,-32767,0,0])}
        with self.assertRaisesRegex(ValueError,"stay neutral"):
            wait_for_xbox(self.x,samples=2,timeout=.10)

    def test_real_full_deflection_preserved(self):
        self.queue=initial(0)
        self.assertTrue(self.x().connected)
        self.queue=sticks([-32767]*4)
        self.assertEqual(self.x().axes,(1.,1.,1.))
        with self.assertRaisesRegex(ValueError,"not neutral"):
            read_neutral(self.x)
        self.assertEqual(self.poll,0)

    def test_new_hold_resets_neutral_counter(self):
        self.queue=initial(0)
        self.events={60:[(2,5,32767)],70:[(2,5,-32767)]}
        wait_for_xbox(self.x)
        self.assertEqual(self.poll,169)

    def test_reopen_requires_new_input(self):
        self.queue=initial(0)
        self.assertTrue(self.x().connected)
        self.queue=[None]
        with self.assertRaisesRegex(ValueError,"disconnected"):
            wait_for_xbox(self.x)
        self.x.fd=101
        self.queue=initial(-32767)
        self.assertFalse(self.x().connected)
        self.assertEqual(self.x.pending_axes,set(range(4)))

    def test_stop_latches_during_wait(self):
        self.queue=initial(0)
        self.events={1:[(1,6,1),(1,7,1)]}
        with self.assertRaisesRegex(ValueError,"stop requested"):
            wait_for_xbox(self.x)
        self.assertTrue(self.x().stop)


if __name__=="__main__":
    Config(sys.argv.pop(1))
    unittest.main(verbosity=2)
