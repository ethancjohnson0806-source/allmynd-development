import os, tempfile, unittest

from allmynd.mind import AllMynd, AUTONOMY_INTERVAL


class TestExperiment001Switches(unittest.TestCase):
    def test_defaults_preserve_prior_behavior(self):
        m = AllMynd()
        ls = m.learning_system
        self.assertTrue(ls.autonomous_mode)
        self.assertTrue(ls.autonomous_breathing_enabled)
        self.assertTrue(ls.world_model_enabled)
        self.assertTrue(ls.simulated_user_enabled)

    def test_switches_persist_roundtrip(self):
        m = AllMynd()
        ls = m.learning_system
        ls.autonomous_mode = False
        ls.autonomous_breathing_enabled = False
        ls.world_model_enabled = False
        ls.simulated_user_enabled = True
        td = tempfile.mkdtemp()
        p = os.path.join(td, 'm.json')
        try:
            m.save(p, quiet=True)
            m2 = AllMynd()
            m2.load(p)
            ls2 = m2.learning_system
            self.assertFalse(ls2.autonomous_breathing_enabled)
            self.assertFalse(ls2.world_model_enabled)
            self.assertTrue(ls2.simulated_user_enabled)
        finally:
            try: os.remove(p)
            except OSError: pass
            try: os.rmdir(td)
            except OSError: pass

    def test_autonomous_breath_respects_breathing_switch(self):
        m = AllMynd()
        ls = m.learning_system
        ls.autonomous_breathing_enabled = False
        ls.autonomous_mode = True
        ls.silence_counter = AUTONOMY_INTERVAL
        # force random path not needed; gate should return None before RNG
        self.assertIsNone(ls.autonomous_breath())

    def test_world_and_simulated_switches_gate_learn(self):
        m = AllMynd()
        ls = m.learning_system
        ls.world_model_enabled = False
        ls.simulated_user_enabled = False
        called = {'world': 0, 'sim': 0}
        ls._learn_from_world_model = lambda: called.__setitem__('world', called['world'] + 1) or None
        ls._learn_from_simulated_user = lambda: called.__setitem__('sim', called['sim'] + 1) or None
        # turn_count 35 hits both %7 and %5 cadence in the same learn call
        m.turn_count = 35
        ls.learn(0.8, ['hello', 'there'], 'hello')
        self.assertEqual(called['world'], 0)
        self.assertEqual(called['sim'], 0)

        ls.world_model_enabled = True
        ls.simulated_user_enabled = True
        m.turn_count = 35
        ls.learn(0.8, ['hello', 'there'], 'hello')
        self.assertEqual(called['world'], 1)
        self.assertEqual(called['sim'], 1)


if __name__ == '__main__':
    unittest.main()
