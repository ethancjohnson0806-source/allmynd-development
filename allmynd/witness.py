"""Witness for current ALL MY'ND.

The Witness observes an experience and forms an *uncertain first reading*.
It records evidence that may challenge that reading, and can recommend a
revision. It never silently rewrites the original observation or an earlier
interpretation: revisions supersede, preserving both.

Readings are deliberately rule-based and modest. They describe observable
signals and rough categories, not understanding.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

# Explicit correction cues. Absence of these is NOT proof that evidence agrees;
# the Witness simply declines to claim a challenge it cannot see.
_CORRECTION_CUES = (
    "actually", "i meant", "i didn't mean", "i did not mean", "no,",
    "that's wrong", "thats wrong", "not what i", "scratch that",
    "instead", "correction", "you misread", "i meant to say",
)

READING_RULES = [
    # (name, pattern, default_confidence)
    ("correction", r"\b(actually|no wait|i meant|scratch that|correction)\b", 0.60),
    ("identity", r"\b(i am|i'm|im|my name|call me|i feel like i)\b", 0.45),
    ("temporal_plan", r"\b(will|going to|tomorrow|later|soon|next)\b", 0.35),
    ("preference", r"\b(like|prefer|want|hate|love|enjoy|dislike)\b", 0.50),
    ("question", r"\?\s*$", 0.30),
    ("factual_claim", r"\b(is|was|are|were|has|have|had|means|equals)\b", 0.40),
]

_STOP = {
    "the", "a", "an", "and", "or", "but", "to", "of", "in", "on", "for", "is",
    "it", "i", "you", "me", "my", "your", "that", "this", "was", "are", "be",
    "with", "at", "so", "do", "did", "not", "im", "i'm", "its", "it's", "just",
    "yeah", "yes", "no", "ok", "okay", "oh", "uh", "um", "lol",
}


def _norm_word(w: str) -> str:
    if len(w) > 4 and w.endswith('s'):
        w = w[:-1]
    return w

def _keywords(text: str) -> set:
    words = re.findall(r"[a-zA-Z']+", (text or "").lower())
    return {_norm_word(w) for w in words if len(w) >= 3 and _norm_word(w) not in _STOP}


class Witness:
    def __init__(self, ledger, confidence_ceiling: float = 0.60):
        self.ledger = ledger
        self.confidence_ceiling = confidence_ceiling
        self.last_interpretation_id: Optional[str] = None

    # -- gating / classification -------------------------------------------
    def should_witness(self, text: str, source: str = "user") -> bool:
        if source != "user":
            return False
        t = (text or "").strip()
        if len(t) < 4:
            return False
        # Skip tiny acknowledgements/noise.
        if len(_keywords(t)) == 0 and len(t) < 12:
            return False
        return True

    def classify(self, text: str) -> Tuple[str, float, str]:
        lowered = (text or "").lower()
        for name, pattern, conf in READING_RULES:
            if re.search(pattern, lowered):
                return name, conf, f"matched rule '{name}'"
        return "observation", 0.30, "no strong rule matched"

    def _related_readings(self, text: str, limit: int = 10) -> List[str]:
        keys = _keywords(text)
        if not keys:
            return []
        related = []
        # Look at recent interpretations across experiences.
        recent = list(self.ledger.interpretations.values())[-50:]
        for interp in reversed(recent):
            exp = self.ledger.experiences.get(interp.experience_id)
            if not exp:
                continue
            overlap = keys & _keywords(exp.text)
            if overlap:
                related.append(interp.id)
                if len(related) >= 2:
                    break
        return related

    def _touch_related(self, text: str, source: str, current_experience_id: str, skip_ids=None):
        """Link new experience as passive evidence to related prior readings."""
        keys = _keywords(text)
        if not keys:
            return []
        skip = set(skip_ids or [])
        touched = []
        recent = list(self.ledger.interpretations.values())[-30:]
        for interp in reversed(recent):
            if interp.experience_id == current_experience_id or interp.id in skip:
                continue
            exp = self.ledger.experiences.get(interp.experience_id)
            if not exp:
                continue
            overlap = keys & _keywords(exp.text)
            if not overlap:
                continue
            note = f"Related later experience ({source}): {str(text)[:160]}"
            # Avoid duplicate evidence spam for identical notes.
            already = False
            for evid_id in (interp.based_on or []):
                ev = self.ledger.evidence.get(evid_id)
                if ev and ev.text == note:
                    already = True
                    break
            if not already:
                evid = self.ledger.add_evidence(interp.experience_id, note, source=source)
                interp.based_on.append(evid)
                try:
                    interp.touch_count = int(getattr(interp, "touch_count", 0)) + 1
                    # Conservative confidence nudge from repeated related evidence.
                    # Hard-capped and never a proof/certainty signal.
                    base = float(getattr(interp, "confidence", 0.3))
                    interp.confidence = round(min(self.confidence_ceiling, max(base, base + 0.01)), 3)
                    interp.uncertainty = round(max(0.0, 1.0 - float(interp.confidence)), 3)
                except Exception:
                    pass
                touched.append({"interpretation_id": interp.id, "evidence_id": evid,
                                "overlap": sorted(list(overlap))[:5]})
            if len(touched) >= 2:
                break
        return touched

    # -- observation -------------------------------------------------------
    def observe(self, experience_id: str, presence: float = 0.5,
                valence: float = 0.0, arousal: float = 0.5,
                stance: Optional[str] = None,
                repeated_word: Optional[str] = None,
                source: str = "user") -> Optional[str]:
        """Form a first reading and return its interpretation ID."""
        exp = self.ledger.experiences.get(experience_id)
        if exp is None:
            raise KeyError(experience_id)
        if not self.should_witness(exp.text, source=source):
            return None

        reading_type, base_conf, rule_note = self.classify(exp.text)
        related = self._related_readings(exp.text)
        touched = self._touch_related(exp.text, source=source, current_experience_id=experience_id)

        parts: List[str] = [f"Type guess: {reading_type} ({rule_note})."]
        if presence >= 0.7:
            parts.append("The exchange showed strong engagement.")
        elif presence <= 0.3:
            parts.append("Little engagement was detected; I may be missing context.")
        else:
            parts.append("Engagement was moderate.")
        if valence > 0.2:
            parts.append("The tone appeared positive.")
        elif valence < -0.2:
            parts.append("The tone appeared strained.")
        else:
            parts.append("The tone was unclear.")
        parts.append(f"Arousal was roughly {arousal:.2f}.")
        if stance:
            parts.append(f"The move looked like '{stance}'.")
        if repeated_word:
            parts.append(f"'{repeated_word}' keeps recurring, so I may be circling.")
        if related:
            parts.append(f"Related prior reading(s): {', '.join(related[:2])}.")
        if touched:
            parts.append(f"Passive evidence touch linked to {len(touched)} prior reading(s).")
        parts.append("This is an uncertain first reading, not a fact.")
        text = " ".join(parts)

        # Small, capped nudge from passive touches (related later evidence).
        # This is bookkeeping, not proof of understanding.
        touch_nudge = min(0.10, 0.02 * len(touched))
        confidence = min(
            self.confidence_ceiling,
            base_conf + 0.10 * abs(valence) + 0.05 * max(0.0, min(1.0, presence)) + touch_nudge,
        )
        iid = self.ledger.interpret(
            experience_id, text,
            confidence=round(confidence, 3),
            uncertainty=round(1.0 - confidence, 3),
            author="witness",
        )
        # store lightweight metadata on interpretation object if available
        interp = self.ledger.interpretations.get(iid)
        if interp is not None:
            try:
                interp.reading_type = reading_type
                interp.touch_count = int(getattr(interp, "touch_count", 0))
            except Exception:
                pass
        self.last_interpretation_id = iid
        return iid

    # -- evidence and revision --------------------------------------------
    def consider_evidence(self, interpretation_id: str, text: str,
                          source: str = "user",
                          challenges: Optional[bool] = None) -> Tuple[str, bool]:
        """Record evidence; return (evidence_id, challenged)."""
        interp = self.ledger.interpretations.get(interpretation_id)
        if interp is None:
            raise KeyError(interpretation_id)
        evid = self.ledger.add_evidence(interp.experience_id, text, source=source)
        # also attach evidence id to interpretation for traceability
        try:
            if evid not in interp.based_on:
                interp.based_on.append(evid)
        except Exception:
            pass
        if challenges is None:
            lowered = (text or "").lower()
            challenged = any(cue in lowered for cue in _CORRECTION_CUES)
        else:
            challenged = bool(challenges)
        return evid, challenged

    def revise_from_evidence(self, interpretation_id: str, evidence_ids: List[str],
                             text: str, confidence: float = 0.6,
                             uncertainty: float = 0.4) -> str:
        """Create a superseding interpretation; the earlier one is preserved."""
        return self.ledger.revise(
            interpretation_id, text, evidence_ids=evidence_ids,
            confidence=confidence, uncertainty=uncertainty, author="witness",
        )

    def note_user_turn(self, previous_interpretation_id: Optional[str],
                       user_text: str, source: str = "user") -> Dict[str, Optional[str]]:
        """Record user text as evidence; revise only when it looks like a correction."""
        if not previous_interpretation_id:
            return {"evidence_id": None, "revised_id": None}
        if previous_interpretation_id not in self.ledger.interpretations:
            return {"evidence_id": None, "revised_id": None}
        evid, challenged = self.consider_evidence(
            previous_interpretation_id, user_text, source=source)
        if not challenged:
            return {"evidence_id": evid, "revised_id": None}
        revised = self.revise_from_evidence(
            previous_interpretation_id, [evid],
            "Earlier reading was challenged by later user clarification. "
            "The original experience and prior reading are preserved; this is a revised, "
            "still-uncertain reading pending more evidence. "
            f"User clarification: {str(user_text)[:160]}",
            confidence=0.55,
            uncertainty=0.45,
        )
        self.last_interpretation_id = revised
        return {"evidence_id": evid, "revised_id": revised}

    # -- introspection -----------------------------------------------------
    def trace(self, interpretation_id: str) -> Dict:
        interp = self.ledger.interpretations.get(interpretation_id)
        if interp is None:
            raise KeyError(interpretation_id)
        return {
            "interpretation": {k: v for k, v in vars(interp).items()},
            "experience": self.ledger.trace(interp.experience_id)["experience"],
        }

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> Dict:
        return {
            "last_interpretation_id": self.last_interpretation_id,
            "confidence_ceiling": self.confidence_ceiling,
        }

    def from_dict(self, data: Dict):
        self.last_interpretation_id = data.get("last_interpretation_id")
        self.confidence_ceiling = data.get("confidence_ceiling", self.confidence_ceiling)
