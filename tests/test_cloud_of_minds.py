import os, tempfile, unittest

from allmynd.cloud_of_minds import CloudOfMinds
from allmynd.mind import AllMynd


class TestCloudOfMinds(unittest.TestCase):
    def test_schedule_is_anonymous_and_intermittent(self):
        c = CloudOfMinds(enabled=True)
        self.assertEqual(c.sense(now=1000.0), 1.0)  # default present
        c.present = True
        c._next_switch = 1005.0
        self.assertEqual(c.sense(now=1004.0), 1.0)
        self.assertEqual(c.sense(now=1006.0), 0.0)  # switched to quiet
        self.assertFalse(c.present)
        # quiet interval should schedule a finite return
        self.assertGreater(c._next_switch, 1006.0)

    def test_disabled_is_quiet(self):
        c = CloudOfMinds(enabled=False)
        self.assertEqual(c.sense(now=1000.0), 0.0)
        self.assertIn("disabled", c.status())

    def test_save_load_roundtrip(self):
        m = AllMynd()
        m.cloud_of_minds.enabled = True
        m.cloud_of_minds.present = False
        m.cloud_of_minds._next_switch = 123.0
        td = tempfile.mkdtemp()
        p = os.path.join(td, "m.json")
        try:
            m.save(p, quiet=True)
            m2 = AllMynd()
            m2.load(p)
            self.assertTrue(m2.cloud_of_minds.enabled)
            self.assertFalse(m2.cloud_of_minds.present)
            self.assertEqual(m2.cloud_of_minds._next_switch, 123.0)
        finally:
            try:
                os.remove(p)
            except OSError:
                pass
            try:
                os.rmdir(td)
            except OSError:
                pass


if __name__ == "__main__":
    unittest.main()
