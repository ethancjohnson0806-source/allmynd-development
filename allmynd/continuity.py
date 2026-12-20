"""Continuity ledger for current ALL MY'ND.

A forward-looking organ: it carries an experience, its first interpretation,
later evidence, and revised interpretations across save/load with traceable
provenance. The original observation and earlier interpretations are never
overwritten -- revisions supersede rather than erase.

This module is standalone. It does not modify the live mind until it is
explicitly wired in.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np

DIM = 128

SOURCES = ("user", "self", "autonomous", "mesh", "external")


@dataclass
class Experience:
    id: str
    turn: int
    source: str
    text: str
    field_state: List[float]
    timestamp: float
    tags: List[str] = field(default_factory=list)


@dataclass
class Interpretation:
    id: str
    experience_id: str
    text: str
    confidence: float
    uncertainty: float
    author: str
    timestamp: float
    based_on: List[str] = field(default_factory=list)
    supersedes: Optional[str] = None
    reading_type: str = ""
    touch_count: int = 0


@dataclass
class Evidence:
    id: str
    experience_id: str
    text: str
    source: str
    timestamp: float


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class ExperienceLedger:
    """A persisted, provenance-carrying record of experience and its readings."""

    def __init__(self, dim: int = DIM, max_experiences: int = 500):
        self.dim = dim
        self.max_experiences = max_experiences
        self.experiences: Dict[str, Experience] = {}
        self.interpretations: Dict[str, Interpretation] = {}
        self.evidence: Dict[str, Evidence] = {}
        self.order: List[str] = []

    # -- recording ---------------------------------------------------------
    def record(self, text: str, field_state, source: str = "user",
               turn: int = 0, tags=None) -> str:
        if source not in SOURCES:
            raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")
        vec = np.asarray(field_state, dtype=np.float32)
        if vec.shape != (self.dim,):
            raise ValueError(f"field_state must have shape ({self.dim},), got {vec.shape}")
        eid = _new_id("exp")
        self.experiences[eid] = Experience(
            id=eid, turn=turn, source=source, text=str(text),
            field_state=vec.tolist(), timestamp=time.time(),
            tags=list(tags or []),
        )
        self.order.append(eid)
        if len(self.order) > self.max_experiences:
            dropped = self.order.pop(0)
            self.experiences.pop(dropped, None)
        return eid

    def interpret(self, experience_id: str, text: str, confidence: float = 0.5,
                  uncertainty: float = 0.5, author: str = "mind") -> str:
        self._require_experience(experience_id)
        iid = _new_id("int")
        self.interpretations[iid] = Interpretation(
            id=iid, experience_id=experience_id, text=str(text),
            confidence=float(confidence), uncertainty=float(uncertainty),
            author=author, timestamp=time.time(),
        )
        return iid

    def add_evidence(self, experience_id: str, text: str, source: str = "user") -> str:
        self._require_experience(experience_id)
        evid = _new_id("ev")
        self.evidence[evid] = Evidence(
            id=evid, experience_id=experience_id, text=str(text),
            source=source, timestamp=time.time(),
        )
        return evid

    def revise(self, interpretation_id: str, text: str, evidence_ids=None,
               confidence: float = 0.5, uncertainty: float = 0.5,
               author: str = "witness") -> str:
        """Create a new interpretation that supersedes, but does not erase, the old."""
        old = self.interpretations.get(interpretation_id)
        if old is None:
            raise KeyError(interpretation_id)
        iid = _new_id("int")
        self.interpretations[iid] = Interpretation(
            id=iid, experience_id=old.experience_id, text=str(text),
            confidence=float(confidence), uncertainty=float(uncertainty),
            author=author, timestamp=time.time(),
            based_on=list(evidence_ids or []), supersedes=old.id,
        )
        return iid

    # -- retrieval ---------------------------------------------------------
    def recall_by_cue(self, query_state, top_n: int = 3,
                      source: Optional[str] = None):
        """Return (experience, similarity) pairs ranked by field similarity."""
        q = np.asarray(query_state, dtype=np.float32)
        if q.shape != (self.dim,):
            raise ValueError(f"query_state must have shape ({self.dim},), got {q.shape}")
        q = q / (np.linalg.norm(q) + 1e-8)
        hits = []
        for eid in self.order:
            exp = self.experiences[eid]
            if source is not None and exp.source != source:
                continue
            vec = np.asarray(exp.field_state, dtype=np.float32)
            sim = float(np.dot(q, vec / (np.linalg.norm(vec) + 1e-8)))
            hits.append((sim, exp))
        hits.sort(key=lambda x: x[0], reverse=True)
        return [(exp, sim) for sim, exp in hits[:top_n]]

    def interpretations_for(self, experience_id: str) -> List[Interpretation]:
        return [i for i in self.interpretations.values()
                if i.experience_id == experience_id]

    def trace(self, experience_id: str) -> Dict:
        """Full provenance chain for one experience."""
        self._require_experience(experience_id)
        ints = self.interpretations_for(experience_id)
        return {
            "experience": asdict(self.experiences[experience_id]),
            "interpretations": [asdict(i) for i in ints],
            "evidence": [asdict(e) for e in self.evidence.values()
                         if e.experience_id == experience_id],
        }

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> Dict:
        return {
            "experiences": {k: asdict(v) for k, v in self.experiences.items()},
            "interpretations": {k: asdict(v) for k, v in self.interpretations.items()},
            "evidence": {k: asdict(v) for k, v in self.evidence.items()},
            "order": list(self.order),
        }

    def from_dict(self, data: Dict):
        self.experiences = {}
        for k, v in (data.get("experiences", {}) or {}).items():
            try:
                self.experiences[k] = Experience(**v)
            except Exception:
                pass
        self.interpretations = {}
        for k, v in (data.get("interpretations", {}) or {}).items():
            try:
                known = {f.name for f in Interpretation.__dataclass_fields__.values()}
                self.interpretations[k] = Interpretation(**{kk: vv for kk, vv in v.items() if kk in known})
            except Exception:
                pass
        self.evidence = {}
        for k, v in (data.get("evidence", {}) or {}).items():
            try:
                self.evidence[k] = Evidence(**v)
            except Exception:
                pass
        self.order = list(data.get("order", []))

    # -- internals ----------------------------------------------------------
    def _require_experience(self, experience_id: str):
        if experience_id not in self.experiences:
            raise KeyError(experience_id)
