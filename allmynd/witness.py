"""Minimal Witness for current ALL MY'ND.

The Witness observes an experience and forms an *uncertain first reading*.
It records evidence that may challenge that reading, and can recommend a
revision. It never silently rewrites the original observation or an earlier
interpretation: revisions supersede, preserving both.

The readings here are deliberately rule-based and modest. They describe
observable signals (engagement, tone, stance, repetition), not understanding.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

# Explicit correction cues. Absence of these is NOT proof that evidence agrees;
# the Witness simply declines to claim a challenge it cannot see.
_CORRECTION_CUES = (
    "actually", "i meant", "i didn't mean", "i did not mean", "no,",
    "that's wrong", "thats wrong", "not what i", "scratch that",
    "instead", "correction", "you misread", "i meant to say",
)


class Witness:
    def __init__(self, ledger, confidence_ceiling: float = 0.55):
        self.ledger = ledger
        self.confidence_ceiling = confidence_ceiling
        self.last_interpretation_id: Optional[str] = None

    # -- observation -------------------------------------------------------
    def observe(self, experience_id: str, presence: float = 0.5,
                valence: float = 0.0, arousal: float = 0.5,
                stance: Optional[str] = None,
                repeated_word: Optional[str] = None) -> str:
        """Form a first reading and return its interpretation ID."""
        if experience_id not in self.ledger.experiences:
            raise KeyError(experience_id)

        parts: List[str] = []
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

        parts.append("This is an uncertain first reading, not a fact.")
        text = " ".join(parts)

        confidence = min(
            self.confidence_ceiling,
            0.30 + 0.15 * abs(valence) + 0.05 * max(0.0, min(1.0, presence)),
        )
        iid = self.ledger.interpret(
            experience_id, text,
            confidence=round(confidence, 3),
            uncertainty=round(1.0 - confidence, 3),
            author="witness",
        )
        self.last_interpretation_id = iid
        return iid

    # -- evidence and revision --------------------------------------------
    def consider_evidence(self, interpretation_id: str, text: str,
                          source: str = "user",
                          challenges: Optional[bool] = None) -> Tuple[str, bool]:
        """Record evidence; return (evidence_id, challenged).

        The Witness flags a challenge but does not revise on its own. Acting
        on the recommendation stays with the mind.
        """
        interp = self.ledger.interpretations.get(interpretation_id)
        if interp is None:
            raise KeyError(interpretation_id)
        evid = self.ledger.add_evidence(interp.experience_id, text, source=source)
        if challenges is None:
            lowered = text.lower()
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
        """Record user text as evidence; revise only when it looks like a correction.

        Returns a dict with evidence_id and revised_id (or None).
        """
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
            "interpretation": {
                k: v for k, v in vars(interp).items()
            },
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
        self.confidence_ceiling = data.get(
            "confidence_ceiling", self.confidence_ceiling)
