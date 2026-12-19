"""Intention / commitment layer for current ALL MY'ND.

Desire is a directional pull. An intention is an owned, durable commitment:
it names a purpose, constraints, review and completion criteria, and records
outcomes. Commitments are created, reviewed, completed, declined, or abandoned
by the mind -- not silently by subsystems.

Standalone for now; not wired into the live turn loop until explicitly chosen.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


STATUSES = ("active", "completed", "declined", "abandoned", "paused", "hold")
ACTION_STATES = (
    "not_started",
    "started_unknown",
    "in_progress",
    "completed",
    "failed",
    "cancelled",
    "waiting",
)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@dataclass
class Outcome:
    timestamp: float
    note: str
    success: Optional[bool] = None
    evidence_ids: List[str] = field(default_factory=list)


@dataclass
class Intention:
    id: str
    purpose: str
    why: str
    source: str  # e.g. desire, user, self, moral_compass
    status: str
    created_turn: int
    created_at: float
    constraints: List[str] = field(default_factory=list)
    completion_criteria: List[str] = field(default_factory=list)
    review_after_turns: Optional[int] = None
    progress: List[str] = field(default_factory=list)
    outcomes: List[Outcome] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    # Explicit action safety: restoring an active intention must not imply the
    # external action can be repeated. Default is conservative.
    action_state: str = "not_started"
    action_note: str = ""

    def is_open(self) -> bool:
        # "hold" is intentionally not open: it stays parked and is not surfaced
        # for review until explicitly resumed.
        return self.status in ("active", "paused")

    def can_resume_action(self) -> bool:
        """True only when there is no ambiguous/started external action."""
        return self.action_state == "not_started" and not self.outcomes


class IntentionLedger:
    def __init__(self):
        self.intentions: Dict[str, Intention] = {}
        self.order: List[str] = []

    def commit(self, purpose: str, why: str = "", source: str = "desire",
               turn: int = 0, constraints=None, completion_criteria=None,
               review_after_turns: Optional[int] = None, metadata=None,
               action_state: str = "not_started", action_note: str = "") -> str:
        if action_state not in ACTION_STATES:
            raise ValueError(f"unknown action_state {action_state!r}")
        iid = _new_id("intn")
        self.intentions[iid] = Intention(
            id=iid, purpose=str(purpose), why=str(why), source=str(source),
            status="active", created_turn=int(turn), created_at=time.time(),
            constraints=list(constraints or []),
            completion_criteria=list(completion_criteria or []),
            review_after_turns=review_after_turns,
            metadata=dict(metadata or {}),
            action_state=action_state,
            action_note=str(action_note or ""),
        )
        self.order.append(iid)
        return iid

    def note_progress(self, intention_id: str, note: str):
        intention = self._get_open(intention_id)
        intention.progress.append(str(note))

    def record_outcome(self, intention_id: str, note: str,
                       success: Optional[bool] = None,
                       evidence_ids=None, status: str = "completed") -> Outcome:
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}")
        intention = self._get(intention_id)
        outcome = Outcome(timestamp=time.time(), note=str(note), success=success,
                          evidence_ids=list(evidence_ids or []))
        intention.outcomes.append(outcome)
        intention.status = status
        if status == "completed":
            intention.action_state = "completed"
        elif status in ("abandoned", "declined"):
            intention.action_state = "cancelled"
        return outcome

    def mark_action_state(self, intention_id: str, state: str, note: str = ""):
        if state not in ACTION_STATES:
            raise ValueError(f"unknown action_state {state!r}")
        intention = self._get(intention_id)
        intention.action_state = state
        if note:
            intention.action_note = str(note)
            intention.progress.append(f"[action:{state}] {note}")
        return intention

    def review_due(self, current_turn: int) -> List[Intention]:
        due = []
        for iid in self.order:
            intention = self.intentions[iid]
            if not intention.is_open() or intention.review_after_turns is None:
                continue
            if current_turn - intention.created_turn >= intention.review_after_turns:
                due.append(intention)
        return due

    def active(self) -> List[Intention]:
        return [self.intentions[i] for i in self.order
                if self.intentions[i].status == "active"]

    def to_dict(self) -> Dict:
        return {
            "intentions": {k: self._intention_to_dict(v)
                           for k, v in self.intentions.items()},
            "order": list(self.order),
        }

    def from_dict(self, data: Dict):
        self.intentions = {k: self._intention_from_dict(v)
                           for k, v in data.get("intentions", {}).items()}
        self.order = list(data.get("order", []))

    def _get(self, intention_id: str) -> Intention:
        if intention_id not in self.intentions:
            raise KeyError(intention_id)
        return self.intentions[intention_id]

    def _get_open(self, intention_id: str) -> Intention:
        intention = self._get(intention_id)
        if not intention.is_open():
            raise ValueError(f"intention {intention_id!r} is not open ({intention.status})")
        return intention

    def _intention_to_dict(self, intention: Intention) -> Dict:
        d = asdict(intention)
        return d

    def _intention_from_dict(self, data: Dict) -> Intention:
        outcomes = [Outcome(**o) for o in data.get("outcomes", [])]
        base = dict(data)
        base["outcomes"] = outcomes
        return Intention(**base)
