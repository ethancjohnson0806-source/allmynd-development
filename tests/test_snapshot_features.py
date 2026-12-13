import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from allmynd.dialogue import DialogueSense, is_question
from allmynd.focus import MapFocus
from allmynd.fluency import Fluency
from allmynd.learnedspeech import LearnedSpeech, inflect
from allmynd.mind import AllMynd
from allmynd.plan import PosTagger
from allmynd.selfreport import SelfReport
import run as runner


class SnapshotFeatureTests(unittest.TestCase):
    def test_map_focus_measures_similarity_learns_and_round_trips(self):
        vectors = {
            "alpha": np.array([1.0, 0.0, 0.0]),
            "bravo": np.array([1.0, 0.0, 0.0]),
            "charlie": np.array([0.0, 1.0, 0.0]),
        }
        mind = SimpleNamespace(
            word_vectors=vectors,
            desire=SimpleNamespace(vector=np.array([1.0, 0.0, 0.0])),
            moral_compass=SimpleNamespace(current_heading=np.array([0.0, 1.0, 0.0])),
        )
        focus = MapFocus()
        score, words = focus.focus_of(mind, "alpha bravo")
        self.assertEqual(words, ["alpha", "bravo"])
        self.assertAlmostEqual(score, 1.0)

        adjusted, feats = focus.adjust(
            mind, [("alpha bravo", None), ("alpha charlie", None)], [1.0, 0.5]
        )
        self.assertEqual(adjusted, [1.0, 0.5])
        self.assertAlmostEqual(feats[0], 1.0)

        focus.learn_choice(
            mind, [("alpha bravo", None), ("alpha charlie", None)], feats, 0
        )
        focus.learn_reaction(mind, ["alpha"])
        self.assertTrue(all(abs(value) <= 0.05 for value in focus.w.values()))
        restored = MapFocus()
        self.assertTrue(restored.from_json(focus.to_json()))
        self.assertEqual(restored.n, focus.n)
        self.assertEqual(restored.turns, focus.turns)

    def test_fluency_learns_local_word_order_and_round_trips(self):
        mind = SimpleNamespace(plan_layer=SimpleNamespace(tagger=PosTagger()))
        fluency = Fluency()
        fluency.hear(mind, "I like ocean. You see water.")
        self.assertEqual(fluency.heard, 2)
        self.assertTrue(fluency.t)
        self.assertTrue(fluency.tpl)
        self.assertGreater(fluency.weight(), 0.0)
        self.assertIsNotNone(fluency.score_of(mind, "I like ocean."))

        adjusted = fluency.adjust(
            mind, [("I like ocean.", None), ("You see water.", None)], [0.2, 0.1]
        )
        self.assertEqual(adjusted, [0.2, 0.1])
        restored = Fluency()
        self.assertTrue(restored.from_json(fluency.to_json()))
        self.assertEqual(restored.heard, fluency.heard)
        self.assertEqual(restored.tpl, fluency.tpl)

    def test_self_report_only_offers_supported_local_conditions(self):
        mind = SimpleNamespace(
            awareness=SimpleNamespace(
                n=11,
                WARMUP=10,
                scores={"overloaded": 0.8, "lost": 0.44, "scattered": 0.6},
            ),
            proprioception=SimpleNamespace(
                last_battery={"percentage": 12, "status": "DISCHARGING"}
            ),
            _last_novelty=0.6,
            dialogue=SimpleNamespace(
                state={"answered": True, "you_asked": True, "i_asked": True}
            ),
        )
        facts = dict(SelfReport().facts(mind))
        self.assertEqual(
            set(facts), {"overloaded", "scattered", "battery", "novel", "answered"}
        )
        self.assertNotIn("lost", facts)

    def test_dialogue_sense_tracks_heuristic_question_turns(self):
        self.assertTrue(is_question("Why are you here"))
        self.assertTrue(is_question("That makes sense?"))
        self.assertFalse(is_question("A calm statement."))

        sense = DialogueSense()
        mind = SimpleNamespace(last_user_input="Are you there?")
        sense.before_reply(mind, "Are you there?")
        sense.after_reply(mind, "Are you there?", "What do you think?")
        mind.last_user_input = "I think so."
        sense.before_reply(mind, "I think so.")
        self.assertEqual(sense.state, {"you_asked": False, "i_asked": True, "answered": True})
        self.assertEqual((sense.you_asked, sense.i_asked, sense.answered, sense.turns), (1, 1, 1, 2))

    def test_learned_speech_filters_shapes_and_inflects_verbs(self):
        speech = LearnedSpeech()
        self.assertTrue(speech._ok(["you", "VERB", "NOUN"]))
        self.assertFalse(speech._ok(["you", "VERB", "VERB"]))
        self.assertEqual(inflect("make", "past"), "made")
        self.assertEqual(inflect("run", "ing"), "running")
        self.assertEqual(inflect("study", "past"), "studied")
        self.assertEqual(inflect("study", "third"), "studies")

    def test_new_runtime_sidecars_round_trip_without_committing_state(self):
        previous = os.getcwd()
        with tempfile.TemporaryDirectory(prefix="allmynd-snapshot-sidecars-") as td:
            try:
                os.chdir(td)
                first = AllMynd()
                first.map_focus.w["habit"] = 0.02
                first.fluency.heard = 17
                first.fluency.tpl = {"i|VERB~base|NOUN": 3}
                save_path = Path(td) / "state.json"
                first.save(str(save_path), quiet=True)

                focus_path = Path(str(save_path) + ".focus.json")
                fluency_path = Path(str(save_path) + ".fluency.json")
                self.assertTrue(focus_path.is_file())
                self.assertTrue(fluency_path.is_file())

                second = AllMynd()
                second.load(str(save_path))
                self.assertAlmostEqual(second.map_focus.w["habit"], 0.02)
                self.assertEqual(second.fluency.heard, 17)
                self.assertEqual(second.fluency.tpl, {"i|VERB~base|NOUN": 3})
            finally:
                os.chdir(previous)

    def test_why_is_an_approximate_read_only_diagnostic(self):
        mind = AllMynd()
        mind.dialogue.prev_reply = "ocean"
        mind._last_final_field = np.ones_like(mind._last_final_field)
        turns = mind.turn_count
        result = mind.why()
        self.assertIn("Why the last reply", result)
        self.assertIn("approximate", result)
        self.assertEqual(mind.turn_count, turns)

    def test_real_turn_wires_dialogue_fluency_and_focus(self):
        mind = AllMynd()
        response = mind.generate_response("The ocean is quiet.")
        self.assertIsInstance(response, str)
        self.assertTrue(response.strip())
        self.assertEqual(mind.dialogue.turns, 1)
        self.assertEqual(mind.fluency.heard, 1)
        self.assertEqual(mind.map_focus.turns, 1)

        output = StringIO()
        with redirect_stdout(output):
            runner.print_commands()
        self.assertIn("/why", output.getvalue())
        self.assertIn("approximate score breakdown", output.getvalue())


    def test_autonomous_thought_is_learned_once(self):
        mind = AllMynd()
        # Keep this generated turn away from the periodic 5th/7th-turn branches.
        mind.turn_count = 1
        with patch.object(
            mind.learning_system,
            "learn",
            wraps=mind.learning_system.learn,
        ) as learn:
            response = mind.learning_system._generate_internal_thought()
        self.assertIsInstance(response, str)
        self.assertTrue(response.strip())
        self.assertEqual(learn.call_count, 1)


if __name__ == "__main__":
    unittest.main()
