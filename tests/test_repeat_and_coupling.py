import os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from allmynd.mind import AllMynd, Window, REP_MIN_COUNT, REP_DAMPEN_START
from semantic_engine.field_coupling import (
    project_field_to_qubits, project_field_to_registers,
    apply_phase_rz, apply_state_rxry, apply_structured_128,
    capture_state, measure_effect, DIM,
)
from semantic_engine.quantum import QuantumState


class TestRepeatDampening(unittest.TestCase):
    def test_repeat_strength_ramps(self):
        w = Window()
        # feed replies so the dominant content word appears k times in last 8
        replies = ['tender calm fire water', 'tender soft light', 'tender deep sound',
                   'tender bright field', 'tender still mind', 'ok then', 'yes now', 'no later']
        for r in replies:
            w.observe_reply(r)
        # after 8, repeat should be detected
        self.assertIsNotNone(w._last_repeat)
        self.assertEqual(w._last_repeat['word'], 'tender')
        k = w._last_repeat['k']
        s = w.repeat_strength()
        self.assertGreaterEqual(k, REP_DAMPEN_START)
        self.assertGreater(s, 0.0)
        self.assertLessEqual(s, 1.0)
        # saturate at/above threshold
        w2 = Window()
        for _ in range(8):
            w2.observe_reply('tender tender tender')
        w2.observe_reply('tender again here')  # keeps window full
        # force-manually: ensure >= REP_MIN_COUNT
        w2._last_repeat = {'word': 'tender', 'k': REP_MIN_COUNT, 'of': 8}
        self.assertEqual(w2.repeat_strength(), 1.0)
        # below start -> 0
        w3 = Window()
        w3._last_repeat = {'word': 'tender', 'k': REP_DAMPEN_START - 1, 'of': 8}
        self.assertEqual(w3.repeat_strength(), 0.0)

    def test_score_candidate_penalizes_repeated_word(self):
        # minimal object with attributes _score_candidate reads
        m = AllMynd.__new__(AllMynd)
        DIMN = 128
        def vec(seed):
            rng = np.random.default_rng(seed); v = rng.normal(0,1,DIMN).astype(np.float32); return v/(np.linalg.norm(v)+1e-9)
        m.word_vectors = {'tender': vec(1), 'bright': vec(2), 'calm': vec(3)}
        m.desire = type('D', (), {'vector': np.zeros(DIMN, dtype=np.float32)})()
        m.moral_compass = type('M', (), {'current_heading': np.zeros(DIMN, dtype=np.float32)})()
        m.nested_memory = type('N', (), {'get_personality': lambda self: np.zeros(DIMN, dtype=np.float32)})()
        m.memory_archive = type('A', (), {'recall': lambda self, f, top_n=3: []})()
        m.window = Window()
        m.window._last_repeat = {'word': 'tender', 'k': 6, 'of': 8}
        baseline = {"reflector": {"recent_words": []}}
        s_repeat = m._score_candidate('tender bright calm', baseline)
        s_fresh = m._score_candidate('bright calm bright', baseline)
        self.assertLess(s_repeat, s_fresh)

    def test_score_candidate_prefers_diverse_over_stutter(self):
        m = AllMynd.__new__(AllMynd)
        DIMN = 128
        def vec(seed):
            rng = np.random.default_rng(seed); v = rng.normal(0,1,DIMN).astype(np.float32); return v/(np.linalg.norm(v)+1e-9)
        m.word_vectors = {'tender': vec(1), 'bright': vec(2), 'calm': vec(3), 'soft': vec(4)}
        m.desire = type('D', (), {'vector': np.zeros(DIMN, dtype=np.float32)})()
        m.moral_compass = type('M', (), {'current_heading': np.zeros(DIMN, dtype=np.float32)})()
        m.nested_memory = type('N', (), {'get_personality': lambda self: np.zeros(DIMN, dtype=np.float32)})()
        m.memory_archive = type('A', (), {'recall': lambda self, f, top_n=3: []})()
        m.window = Window()
        m.window._last_repeat = None
        baseline = {"reflector": {"recent_words": []}}
        stutter = m._score_candidate('tender tender tender tender', baseline)
        diverse = m._score_candidate('tender bright calm soft', baseline)
        self.assertLess(stutter, diverse)

    def test_score_candidate_gives_modest_input_grounding_preference(self):
        """Input-leverage wave: prefer candidates aligned with this turn's
        input field/content words, without requiring those attributes."""
        m = AllMynd.__new__(AllMynd)
        DIMN = 128
        def vec(seed):
            rng = np.random.default_rng(seed); v = rng.normal(0,1,DIMN).astype(np.float32)
            return v/(np.linalg.norm(v)+1e-9)
        m.word_vectors = {'tender': vec(1), 'bright': vec(2), 'calm': vec(3), 'soft': vec(4)}
        m.desire = type('D', (), {'vector': np.zeros(DIMN, dtype=np.float32)})()
        m.moral_compass = type('M', (), {'current_heading': np.zeros(DIMN, dtype=np.float32)})()
        m.nested_memory = type('N', (), {'get_personality': lambda self: np.zeros(DIMN, dtype=np.float32)})()
        m.memory_archive = type('A', (), {'recall': lambda self, f, top_n=3: []})()
        m.window = Window()
        m.window._last_repeat = None
        baseline = {"reflector": {"recent_words": []}}
        plain = m._score_candidate('tender bright calm soft', baseline)
        m._last_input_field = m.word_vectors['tender']
        m._last_input_words = ['tender', 'bright']
        grounded = m._score_candidate('tender bright calm soft', baseline)
        self.assertGreater(grounded, plain)
        # Bounded so grounding cannot overwhelm the other signals.
        self.assertLess(grounded - plain, 0.25)

    def test_score_candidate_penalizes_connector_pronoun_chains(self):
        """Template-break wave: prefer less connector/pronoun-chain soup."""
        m = AllMynd.__new__(AllMynd)
        DIMN = 128
        def vec(seed):
            rng = np.random.default_rng(seed); v = rng.normal(0,1,DIMN).astype(np.float32)
            return v/(np.linalg.norm(v)+1e-9)
        words = ['tender', 'bright', 'calm', 'soft', 'warm', 'fish', 'pond', 'tail']
        m.word_vectors = {w: vec(i + 1) for i, w in enumerate(words)}
        m.desire = type('D', (), {'vector': np.zeros(DIMN, dtype=np.float32)})()
        m.moral_compass = type('M', (), {'current_heading': np.zeros(DIMN, dtype=np.float32)})()
        m.nested_memory = type('N', (), {'get_personality': lambda self: np.zeros(DIMN, dtype=np.float32)})()
        m.memory_archive = type('A', (), {'recall': lambda self, f, top_n=3: []})()
        m.window = Window()
        m.window._last_repeat = None
        baseline = {"reflector": {"recent_words": []}}
        chained = 'I make tender bright so you have calm soft but I open warm fish.'
        stopped = 'Tender bright calm. you have soft warm fish pond tail.'
        self.assertLess(m._score_candidate(chained, baseline), m._score_candidate(stopped, baseline))

    def test_window_tracks_starters_and_persists(self):
        w = Window()
        for _ in range(4):
            w.observe_reply('Thinking about flower water')
        self.assertLess(w.start_penalty('thinking'), 1.0)
        self.assertGreaterEqual(w.start_penalty('thinking'), 0.25)
        self.assertEqual(w.start_penalty('flower'), 1.0)
        self.assertEqual(w.start_penalty('and'), 1.0)
        w2 = Window()
        w2.from_dict(w.to_dict())
        self.assertEqual(list(w2.recent_starters), ['thinking'] * 4)
        self.assertEqual(w2.start_penalty('thinking'), w.start_penalty('thinking'))

    def test_score_candidate_penalizes_repeated_opener(self):
        m = AllMynd.__new__(AllMynd)
        DIMN = 128
        def vec(seed):
            rng = np.random.default_rng(seed); v = rng.normal(0,1,DIMN).astype(np.float32)
            return v/(np.linalg.norm(v)+1e-9)
        words = ['thinking', 'flower', 'water', 'calm', 'soft', 'bright']
        m.word_vectors = {w: vec(i + 1) for i, w in enumerate(words)}
        m.desire = type('D', (), {'vector': np.zeros(DIMN, dtype=np.float32)})()
        m.moral_compass = type('M', (), {'current_heading': np.zeros(DIMN, dtype=np.float32)})()
        m.nested_memory = type('N', (), {'get_personality': lambda self: np.zeros(DIMN, dtype=np.float32)})()
        m.memory_archive = type('A', (), {'recall': lambda self, f, top_n=3: []})()
        m.window = Window()
        for _ in range(4):
            m.window.observe_reply('Thinking about flower water')
        m.window._last_repeat = None
        baseline = {"reflector": {"recent_words": []}}
        self.assertLess(m._score_candidate('thinking flower calm', baseline),
                        m._score_candidate('flower calm soft', baseline))

    def test_reinforce_word_strength_dampens_drift_words(self):
        m = AllMynd.__new__(AllMynd)
        m.window = Window()
        m.word_strength = {'thinking': 2.0, 'flower': 2.0}
        m.is_valid_vocabulary_word = lambda w: w in m.word_strength
        for _ in range(6):
            m.window.observe_reply('Thinking about water now')
        m._reinforce_word_strength('thinking', 1.08)
        m._reinforce_word_strength('flower', 1.08)
        self.assertLess(m.word_strength['thinking'], m.word_strength['flower'])
        # Still reinforced, never erased.
        self.assertGreater(m.word_strength['thinking'], 2.0)


class TestFieldCoupling(unittest.TestCase):
    def test_project_uses_all_dims(self):
        field = np.arange(DIM, dtype=np.float64)
        drives = project_field_to_qubits(field, 12)
        self.assertEqual(drives.shape, (12,))
        self.assertTrue(np.all(np.diff(drives) > 0))  # increasing block means

    def test_structured_registers_shape(self):
        field = np.random.default_rng(0).normal(0,1,DIM)
        regs = project_field_to_registers(field)
        self.assertEqual(set(regs.keys()), {'intention','attention','memory'})
        for v in regs.values():
            self.assertEqual(v.shape, (4,))

    def test_phase_rz_zero_init_no_prob_change(self):
        field = np.random.default_rng(1).normal(0,1,DIM)
        q = QuantumState(n_qubits=12)  # |000..0>
        before = capture_state(q)
        apply_phase_rz(q, field, angle_scale=np.pi/8, projection='full')
        after = capture_state(q)
        m = measure_effect(before, after)
        self.assertLess(m['max_prob_delta'], 1e-9)
        self.assertAlmostEqual(m['norm_after'], 1.0, places=6)

    def test_state_rxry_changes_probs_on_zero(self):
        field = np.random.default_rng(2).normal(0,1,DIM)
        q = QuantumState(n_qubits=12)
        before = capture_state(q)
        apply_state_rxry(q, field, angle_scale=np.pi/8, axis='ry', projection='full')
        after = capture_state(q)
        m = measure_effect(before, after)
        self.assertGreater(m['prob_l1'], 1e-4)
        self.assertAlmostEqual(m['norm_after'], 1.0, places=6)

    def test_structured_responds_to_field(self):
        f_zero = np.zeros(DIM)
        f_rand = np.random.default_rng(3).normal(0,1,DIM)
        def run(f):
            q = QuantumState(n_qubits=12)
            for i in range(q.n): q.sim.apply('H', i)
            b = capture_state(q)
            apply_structured_128(q, f, angle_scale=np.pi/8)
            a = capture_state(q)
            return measure_effect(b, a)['prob_l1']
        self.assertNotAlmostEqual(run(f_zero), run(f_rand), places=6)


if __name__ == '__main__':
    unittest.main()

    def test_window_persists_recent_replies_and_refreshes_early(self):
        w = Window()
        for _ in range(3):
            w.observe_reply('thinking about flower water')
        # should detect before full REP_WINDOW=8
        self.assertIsNotNone(w._last_repeat)
        self.assertEqual(w._last_repeat['word'], 'thinking')
        self.assertGreaterEqual(w._last_repeat['k'], REP_DAMPEN_START)
        d = w.to_dict()
        w2 = Window()
        w2.from_dict(d)
        self.assertEqual(len(w2.recent_replies), 3)
        self.assertIsNotNone(w2._last_repeat)
        self.assertEqual(w2._last_repeat['word'], 'thinking')

    def test_recent_word_penalty_is_mild_and_selective(self):
        w = Window()
        for _ in range(6):
            w.observe_reply('thinking about flower water')
        p_thinking = w.recent_word_penalty('thinking')
        p_rare = w.recent_word_penalty('unusual')
        p_func = w.recent_word_penalty('and')
        self.assertLess(p_thinking, 1.0)
        self.assertGreaterEqual(p_thinking, 0.40)
        self.assertEqual(p_rare, 1.0)
        self.assertEqual(p_func, 1.0)
