import unittest

from allmynd.mind import AllMynd
from allmynd.structure_field import continuity_structure_vector


class TestStructureField(unittest.TestCase):
    def test_zero_when_empty(self):
        m = AllMynd()
        m.continuity.experiences.clear()
        m.continuity.interpretations.clear()
        m.continuity.evidence.clear()
        v = continuity_structure_vector(m)
        self.assertEqual(v.shape, (128,))
        self.assertAlmostEqual(float((v ** 2).sum()), 0.0, places=6)

    def test_deterministic_and_bounded_with_structure(self):
        m = AllMynd()
        m.continuity.experiences.clear()
        m.continuity.interpretations.clear()
        m.continuity.evidence.clear()
        eid = m.continuity.record("hello there", m.state, source="user", turn=1)
        iid = m.continuity.interpret(eid, "mild greeting", confidence=0.4, uncertainty=0.6, author="witness")
        m.continuity.interpretations[iid].reading_type = "observation"
        v1 = continuity_structure_vector(m)
        v2 = continuity_structure_vector(m)
        self.assertEqual(v1.shape, (128,))
        self.assertAlmostEqual(float(((v1 - v2) ** 2).sum()), 0.0, places=6)
        n = float((v1 ** 2).sum() ** 0.5)
        self.assertTrue(abs(n - 1.0) < 1e-5)


if __name__ == "__main__":
    unittest.main()
