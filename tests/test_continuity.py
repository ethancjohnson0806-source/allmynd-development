"""Tests for the continuity ledger -- the witness/memory handoff condition."""
import json
import os
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from allmynd.continuity import ExperienceLedger
from allmynd.mind import AllMynd, AUTONOMY_INTERVAL
from allmynd.intention import IntentionLedger


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        self.ledger = ExperienceLedger()
        rng = np.random.default_rng(7)
        self.v1 = rng.normal(size=128).astype(np.float32)
        self.v2 = rng.normal(size=128).astype(np.float32)

    def test_round_trip_preserves_full_provenance(self):
        # 1. An experience arrives from the user.
        eid = self.ledger.record("I feel like I'm circling.", self.v1,
                                 source="user", turn=12)
        # 2. The mind forms an uncertain first interpretation.
        first = self.ledger.interpret(eid, "The user is frustrated.",
                                      confidence=0.35, uncertainty=0.7)
        # 3. Save and restart.
        restored = ExperienceLedger()
        restored.from_dict(json.loads(json.dumps(self.ledger.to_dict())))

        # 4. Retrieve by meaningful cue.
        hits = restored.recall_by_cue(self.v1, top_n=1)
        self.assertEqual(hits[0][0].id, eid)
        self.assertEqual(hits[0][0].source, "user")

        # 5. New evidence challenges the first reading.
        ev = restored.add_evidence(eid, "Actually I was thinking aloud.",
                                   source="user")
        # 6. Revise without erasing the original.
        revised = restored.revise(first, "The user was thinking aloud.",
                                  evidence_ids=[ev], confidence=0.8,
                                  uncertainty=0.2)

        trace = restored.trace(eid)
        ids = {i["id"] for i in trace["interpretations"]}
        self.assertEqual(ids, {first, revised})
        old = next(i for i in trace["interpretations"] if i["id"] == first)
        new = next(i for i in trace["interpretations"] if i["id"] == revised)
        self.assertEqual(new["supersedes"], first)
        self.assertEqual(new["based_on"], [ev])
        self.assertEqual(trace["experience"]["text"], "I feel like I'm circling.")

    def test_attribution_separates_external_and_generated(self):
        self.ledger.record("hello", self.v1, source="user")
        self.ledger.record("a thought about hello", self.v2,
                           source="autonomous")
        self.assertEqual(len(self.ledger.recall_by_cue(self.v1, source="user")), 1)
        self.assertEqual(
            len(self.ledger.recall_by_cue(self.v1, source="autonomous")), 1)

    def test_unknown_source_rejected(self):
        with self.assertRaises(ValueError):
            self.ledger.record("x", self.v1, source="mystery")


class IntentionTests(unittest.TestCase):
    def test_commitment_round_trip_preserves_status_and_outcomes(self):
        ledger = IntentionLedger()
        iid = ledger.commit("stay with the question", why="avoid reflex answer",
                            source="desire", turn=4,
                            constraints=["be honest about uncertainty"],
                            completion_criteria=["one clear reply"],
                            review_after_turns=3)
        ledger.note_progress(iid, "noticed urge to guess")
        ledger.record_outcome(iid, "answered clearly", success=True, status="completed")
        restored = IntentionLedger()
        restored.from_dict(json.loads(json.dumps(ledger.to_dict())))
        it = restored.intentions[iid]
        self.assertEqual(it.status, "completed")
        self.assertEqual(it.action_state, "completed")
        self.assertEqual(it.progress, ["noticed urge to guess"])
        self.assertTrue(it.outcomes[0].success)
        self.assertTrue(restored.review_due(10) == [])

    def test_open_commitment_becomes_due_for_review(self):
        ledger = IntentionLedger()
        iid = ledger.commit("check source", turn=1, review_after_turns=2)
        self.assertEqual([i.id for i in ledger.review_due(3)], [iid])
        ledger.record_outcome(iid, "deferred", status="paused")
        # paused stays open: it can still come up for review
        self.assertEqual([i.id for i in ledger.review_due(10)], [iid])
        # hold parks it: not open, not surfaced for review
        iid2 = ledger.commit("park this", turn=1, review_after_turns=1)
        ledger.record_outcome(iid2, "parked", status="hold")
        self.assertEqual(ledger.review_due(10), [ledger.intentions[iid]])

    def test_action_state_blocks_unsafe_resume_and_round_trips(self):
        ledger = IntentionLedger()
        iid = ledger.commit("send message", source="user", turn=1)
        self.assertEqual(ledger.intentions[iid].action_state, "not_started")
        self.assertTrue(ledger.intentions[iid].can_resume_action())
        ledger.mark_action_state(iid, "started_unknown", "sent but no confirmation")
        self.assertFalse(ledger.intentions[iid].can_resume_action())
        restored = IntentionLedger()
        restored.from_dict(json.loads(json.dumps(ledger.to_dict())))
        it = restored.intentions[iid]
        self.assertEqual(it.action_state, "started_unknown")
        self.assertIn("sent but no confirmation", it.action_note)
        self.assertFalse(it.can_resume_action())


class VocabularyHygieneTests(unittest.TestCase):
    def test_clean_vocabulary_removes_parenthesized_and_model_leak_artifacts(self):
        from semantic_engine.query import BigramSystem, PhraseSystem
        mind = AllMynd.__new__(AllMynd)
        mind.word_vectors = {"hello": 1, "(deepseek)": 2}
        mind.word_vectors_ternary = {"hello": 3, "(deepseek)": 4}
        mind.word_strength = {"hello": 1.0, "(deepseek)": 2.9, "deepseek": 2.5}
        mind.phrase_system = PhraseSystem()
        mind.phrase_system.phrases["you hear (deepseek)"] = object()
        mind.phrase_vectors = {"you hear (deepseek)": 1}
        mind.bigram_system = BigramSystem()
        mind.bigram_system.observe("hear", "(deepseek)", 3.0)
        removed = mind.clean_vocabulary()
        self.assertIn("(deepseek)", removed)
        self.assertIn("deepseek", removed)
        self.assertIn("you hear (deepseek)", removed)
        self.assertEqual(set(mind.word_vectors), {"hello"})
        self.assertEqual(set(mind.word_strength), {"hello"})
        self.assertEqual(set(mind.word_vectors_ternary), {"hello"})
        self.assertEqual(mind.phrase_system.phrases, {})
        self.assertEqual(mind.phrase_vectors, {})
        self.assertEqual(dict(mind.bigram_system.transitions), {})

    def test_is_valid_vocabulary_word_rejects_noise_tokens(self):
        mind = AllMynd.__new__(AllMynd)
        self.assertTrue(mind.is_valid_vocabulary_word("hello"))
        self.assertTrue(mind.is_valid_vocabulary_word("try"))
        self.assertTrue(mind.is_valid_vocabulary_word("sky"))
        self.assertTrue(mind.is_valid_vocabulary_word("a"))
        self.assertTrue(mind.is_valid_vocabulary_word("I".lower()))
        self.assertFalse(mind.is_valid_vocabulary_word("mh"))
        self.assertFalse(mind.is_valid_vocabulary_word("wsnt"))
        self.assertFalse(mind.is_valid_vocabulary_word("2+2="))
        self.assertFalse(mind.is_valid_vocabulary_word("_"))
        self.assertFalse(mind.is_valid_vocabulary_word("s"))
        self.assertFalse(mind.is_valid_vocabulary_word("(deepseek)"))


class LiveWiringTests(unittest.TestCase):
    def test_experience_attribution_and_field_memory_survive_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            os.chdir(directory)
            try:
                state_path = str(Path(directory) / "state.json")
                mind = AllMynd()
                mind.generate_response("hello, how are you?")
                sources = {e.source for e in mind.continuity.experiences.values()}
                self.assertIn("user", sources)
                self.assertIn("self", sources)
                expected = len(mind.field_memory.buffer)
                self.assertGreater(expected, 0)
                mind.save(state_path)

                restored = AllMynd()
                restored.load(state_path)
                self.assertEqual(
                    {e.source for e in restored.continuity.experiences.values()},
                    sources,
                )
                self.assertEqual(len(restored.field_memory.buffer), expected)
            finally:
                os.chdir(previous)


    def test_autonomous_breath_is_attributed_and_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            os.chdir(directory)
            original_random = random.random
            try:
                state_path = str(Path(directory) / "state.json")
                mind = AllMynd()
                mind.generate_response("hello")
                before = sum(1 for e in mind.continuity.experiences.values()
                             if e.source == "autonomous")
                random.random = lambda: 0.0
                mind.learning_system.silence_counter = AUTONOMY_INTERVAL
                thought = mind.autonomous_breath()
                self.assertIsNotNone(thought)
                after = sum(1 for e in mind.continuity.experiences.values()
                            if e.source == "autonomous")
                self.assertEqual(after, before + 1)
                mind.save(state_path)

                restored = AllMynd()
                restored.load(state_path)
                self.assertTrue(any(
                    e.source == "autonomous"
                    for e in restored.continuity.experiences.values()))
            finally:
                random.random = original_random
                os.chdir(previous)

    def test_trace_pointers_survive_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            os.chdir(directory)
            try:
                state_path = str(Path(directory) / "state.json")
                mind = AllMynd()
                mind.generate_response("I feel confused")
                mind.generate_response("actually I meant I was curious, not upset")
                self.assertIsNotNone(mind._last_revision_id)
                mind.save(state_path)

                restored = AllMynd()
                restored.load(state_path)
                self.assertIsNotNone(restored._last_witness_id)
                self.assertEqual(restored._last_revision_id, mind._last_revision_id)
                self.assertNotEqual(restored.trace_last(), "No witness trace yet.")
                self.assertNotEqual(restored.trace_revision(), "No revision yet.")
            finally:
                os.chdir(previous)

    def test_development_trace_records_and_survives_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            os.chdir(directory)
            try:
                state_path = str(Path(directory) / "state.json")
                mind = AllMynd()
                before = len(mind.development_trace.order)
                mind.generate_response("hello there")
                self.assertGreater(len(mind.development_trace.order), before)
                last = mind.development_trace.last()
                self.assertIsNotNone(last)
                self.assertEqual(last.source, "user")
                self.assertNotEqual(mind.trace_development(), "No development trace yet.")
                mind.save(state_path)

                restored = AllMynd()
                restored.load(state_path)
                self.assertEqual(len(restored.development_trace.order),
                                 len(mind.development_trace.order))
                self.assertNotEqual(restored.trace_development(), "No development trace yet.")
            finally:
                os.chdir(previous)

    def test_intentions_survive_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            os.chdir(directory)
            try:
                state_path = str(Path(directory) / "state.json")
                mind = AllMynd()
                iid = mind.intentions.commit("stay clear", why="test", source="desire", turn=1,
                                             completion_criteria=["done"], review_after_turns=2)
                mind.save(state_path)
                restored = AllMynd()
                restored.load(state_path)
                self.assertIn(iid, restored.intentions.intentions)
                self.assertEqual(restored.intentions.intentions[iid].purpose, "stay clear")
            finally:
                os.chdir(previous)

    def test_intention_change_links_continuity_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            os.chdir(directory)
            try:
                random.seed(0); np.random.seed(0)
                mind = AllMynd()
                # Create a witnessed experience so there is a target reading.
                mind.generate_response("I like coding at night")
                cand = {
                    "purpose": "explore code", "why": "test", "source": "desire",
                    "constraints": [], "completion_criteria": ["recorded"], "review_after_turns": 5,
                }
                iid = mind.intentions.commit(**cand, turn=mind.turn_count)
                mind.record_intention_change(iid, "commit", "(none)", "(none)", "active", "not_started", cand.get("purpose", ""))
                # A continuity self-experience was recorded and evidence linked.
                exp = [e for e in mind.continuity.experiences.values() if 'intention' in (e.tags or [])]
                self.assertTrue(exp)
                self.assertIsNotNone(getattr(mind, '_last_witness_evidence_id', None))
                # Development trace captured the change.
                last = mind.development_trace.last()
                self.assertIsNotNone(last)
                summary = last.summary if hasattr(last, 'summary') else last.get('summary', '')
                self.assertIn('intention', summary)
            finally:
                os.chdir(previous)

    def test_common_sense_consult_records_read_only_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            os.chdir(directory)
            try:
                random.seed(0); np.random.seed(0)
                mind = AllMynd()
                mind.generate_response("I like coding at night")
                before = len(mind.continuity.experiences)
                res = mind.record_common_sense_evidence("dog is-a animal", "YES", "test why")
                self.assertIsNotNone(res)
                self.assertGreater(len(mind.continuity.experiences), before)
                exps = [e for e in mind.continuity.experiences.values() if 'common_sense' in (e.tags or [])]
                self.assertTrue(exps)
                # Must not mutate identity/goals.
                self.assertEqual(mind.self_model.name, "ALL MY'ND")
                self.assertEqual(len(mind.intentions.order), 0)
            finally:
                os.chdir(previous)

    def test_self_model_guarded_update_rejects_unknown_and_implicit(self):
        from allmynd.self_model import SelfModel
        sm = SelfModel()
        sm.guarded_update('name', 'Test Name', turn=1, source='user')
        self.assertEqual(sm.name, 'Test Name')
        with self.assertRaises(ValueError):
            sm.guarded_update('name', 'X', turn=2, source='random')
        with self.assertRaises(ValueError):
            sm.guarded_update('goals', 'take over', turn=2, source='user')
        # protected field direct setter route only
        with self.assertRaises(ValueError):
            sm.guarded_update('self_labels', ['hacker'], turn=2, source='user')

    def test_action_idempotency_fields_persist_and_block_resume(self):
        ledger = IntentionLedger()
        iid = ledger.commit("send msg", why="user", source="user", turn=1)
        ledger.mark_action_state(iid, "started_unknown", "asked external system", action_id="act_123", idempotency_key="idem_1")
        restored = IntentionLedger()
        restored.from_dict(json.loads(json.dumps(ledger.to_dict())))
        it = restored.intentions[iid]
        self.assertEqual(it.action_id, "act_123")
        self.assertEqual(it.idempotency_key, "idem_1")
        self.assertFalse(it.can_resume_action())

    def test_idempotency_key_conflict_is_blocked(self):
        ledger = IntentionLedger()
        a = ledger.commit("first", why="u", source="user", turn=1)
        b = ledger.commit("second", why="u", source="user", turn=1)
        ledger.mark_action_state(a, "started_unknown", "sent", idempotency_key="same-key")
        with self.assertRaises(ValueError):
            ledger.mark_action_state(b, "started_unknown", "sent again", idempotency_key="same-key")

    def test_ambiguous_action_cannot_complete_without_trace(self):
        ledger = IntentionLedger()
        iid = ledger.commit("send msg", why="user", source="user", turn=1)
        ledger.mark_action_state(iid, "started_unknown", "asked external system; no receipt")
        with self.assertRaises(ValueError):
            ledger.mark_action_state(iid, "completed", "looks done")
        # With trace id it can be completed explicitly.
        ledger.mark_action_state(iid, "completed", "confirmed", action_id="act_ok")
        self.assertEqual(ledger.intentions[iid].action_state, "completed")

    def test_record_outcome_cannot_complete_ambiguous_action_without_trace(self):
        ledger = IntentionLedger()
        iid = ledger.commit("send msg", why="user", source="user", turn=1)
        ledger.mark_action_state(iid, "started_unknown", "asked external system; no receipt")
        with self.assertRaises(ValueError):
            ledger.record_outcome(iid, "looks done", status="completed")
        self.assertEqual(ledger.intentions[iid].status, "active")
        self.assertEqual(ledger.intentions[iid].action_state, "started_unknown")
        self.assertEqual(ledger.intentions[iid].outcomes, [])
        # With a receipt, explicit completion is allowed.
        ledger.record_action_receipt(iid, {"action_id": "act_ok", "note": "confirmed"}, note="confirmed")
        ledger.record_outcome(iid, "confirmed done", status="completed")
        self.assertEqual(ledger.intentions[iid].status, "completed")
        self.assertEqual(ledger.intentions[iid].action_state, "completed")

    def test_state_authority_blocks_non_explicit_identity_source(self):
        mind = AllMynd.__new__(AllMynd)
        # minimal: call method directly
        from allmynd.mind import AllMynd as M
        self.assertFalse(M.authorize_protected_change(mind, "identity", source="system"))
        self.assertTrue(M.authorize_protected_change(mind, "identity", source="user"))

    def test_identity_change_records_continuity(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            os.chdir(directory)
            try:
                random.seed(0); np.random.seed(0)
                mind = AllMynd()
                mind.generate_response("hello there")
                before = len(mind.continuity.experiences)
                res = mind.record_identity_change("name", "ALL MY'ND", "Test", source="user")
                self.assertIsNotNone(res)
                self.assertGreater(len(mind.continuity.experiences), before)
                exps = [e for e in mind.continuity.experiences.values() if 'identity' in (e.tags or [])]
                self.assertTrue(exps)
            finally:
                os.chdir(previous)

    def test_common_sense_evidence_touches_witness_reading_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            os.chdir(directory)
            try:
                random.seed(0); np.random.seed(0)
                mind = AllMynd()
                mind.generate_response("I like coding at night")
                wid = mind._last_witness_id
                self.assertIsNotNone(wid)
                interp = mind.continuity.interpretations[wid]
                before_touch = int(getattr(interp, "touch_count", 0))
                before_conf = float(getattr(interp, "confidence", 0.0))
                before_intentions = len(mind.intentions.order)
                before_name = mind.self_model.name
                res = mind.record_common_sense_evidence("coding", "supported", why="test")
                self.assertIsNotNone(res)
                self.assertEqual(int(getattr(interp, "touch_count", 0)), before_touch + 1)
                self.assertGreaterEqual(float(getattr(interp, "confidence", 0.0)), before_conf)
                self.assertTrue(any(eid in mind.continuity.evidence for eid in (interp.based_on or [])))
                # read-only: no identity/intention drift
                self.assertEqual(len(mind.intentions.order), before_intentions)
                self.assertEqual(mind.self_model.name, before_name)
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
