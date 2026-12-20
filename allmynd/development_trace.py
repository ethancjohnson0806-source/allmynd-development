"""Small, honest development trace for current ALL MY'ND.

A development trace does not explain thoughts or claim understanding. It
records observable effects of a turn: what changed in the mind's own durable
state, which experience was attributed, and whether the Witness read or
revised anything. This is a bookkeeping layer so later sessions can answer
"what did this experience change?" without inventing a causal story.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


def _new_id() -> str:
    return "dev_" + uuid.uuid4().hex[:12]


@dataclass
class DevelopmentEvent:
    id: str
    turn: int
    timestamp: float
    source: str
    changes: List[Dict[str, Any]] = field(default_factory=list)
    experience_ids: List[str] = field(default_factory=list)
    witness_id: Optional[str] = None
    evidence_id: Optional[str] = None
    revision_id: Optional[str] = None
    stance: Optional[str] = None
    summary: str = ""


class DevelopmentTrace:
    """Append-only ledger of observable turn effects.

    Records are conservative: only differences that can be measured in state
    counters/magnitudes are listed. Missing fields are tolerated so old saves
    and unusual code paths (e.g. early returns) cannot break a turn.
    """

    def __init__(self, max_events: int = 500) -> None:
        self.events: Dict[str, DevelopmentEvent] = {}
        self.order: List[str] = []
        self.max_events = max(1, int(max_events))

    @staticmethod
    def snapshot(mind) -> Dict[str, Any]:
        """Capture cheap, observable counters before a turn mutates state."""
        nm = getattr(mind, "nested_memory", None)
        fm = getattr(mind, "field_memory", None)
        ma = getattr(mind, "memory_archive", None)
        ps = getattr(mind, "phrase_system", None)
        il = getattr(mind, "internal_thoughts", None)
        it = getattr(mind, "intentions", None)
        return {
            "words": len(getattr(mind, "word_vectors", {}) or {}),
            "word_strength_sum": round(sum((getattr(mind, "word_strength", {}) or {}).values()), 6),
            "deep_strength": round(float(getattr(nm, "deep_strength", 0.0)), 6),
            "medium_states": len(getattr(nm, "medium", []) or []),
            "field_buffer": len(getattr(fm, "buffer", []) or []),
            "archive_entries": len(getattr(ma, "entries", []) or []),
            "phrases": len(getattr(ps, "phrases", {}) or {}),
            "thoughts": len(il or []),
            "intentions": len(getattr(it, "intentions", {}) or {}) if it is not None else 0,
        }

    @staticmethod
    def _diff(before: Dict[str, Any], after: Dict[str, Any]) -> List[Dict[str, Any]]:
        changes = []
        for key in after:
            b = before.get(key)
            a = after.get(key)
            if b == a:
                continue
            try:
                delta = round(float(a) - float(b), 6)
                changes.append({"field": key, "before": b, "after": a, "delta": delta})
            except (TypeError, ValueError):
                changes.append({"field": key, "before": b, "after": a})
        return changes

    def record(self, mind, before: Dict[str, Any], source: str,
               experience_ids=None, witness_id=None, evidence_id=None,
               revision_id=None, stance=None) -> Optional[DevelopmentEvent]:
        after = self.snapshot(mind)
        changes = self._diff(before, after)
        if not changes and not (witness_id or evidence_id or revision_id):
            return None
        eid = _new_id()
        ev = DevelopmentEvent(
            id=eid,
            turn=int(getattr(mind, "turn_count", 0)),
            timestamp=time.time(),
            source=str(source),
            changes=changes,
            experience_ids=list(experience_ids or []),
            witness_id=witness_id,
            evidence_id=evidence_id,
            revision_id=revision_id,
            stance=stance,
            summary=self._summarize(changes, witness_id, evidence_id, revision_id),
        )
        self.events[eid] = ev
        self.order.append(eid)
        self._trim()
        return ev

    def _trim(self) -> None:
        while len(self.order) > self.max_events:
            old = self.order.pop(0)
            self.events.pop(old, None)

    def record_manual(self, *, turn: int, source: str, summary: str,
                      changes=None, experience_ids=None, witness_id=None,
                      evidence_id=None, revision_id=None, stance=None) -> DevelopmentEvent:
        eid = _new_id()
        ev = DevelopmentEvent(
            id=eid,
            turn=int(turn),
            timestamp=time.time(),
            source=str(source),
            changes=list(changes or []),
            experience_ids=list(experience_ids or []),
            witness_id=witness_id,
            evidence_id=evidence_id,
            revision_id=revision_id,
            stance=stance,
            summary=str(summary),
        )
        self.events[eid] = ev
        self.order.append(eid)
        self._trim()
        return ev

    @staticmethod
    def _summarize(changes, witness_id, evidence_id, revision_id) -> str:
        bits = []
        for c in changes[:6]:
            f = c["field"]
            if "delta" in c:
                bits.append(f"{f} {c['before']}->{c['after']} ({c['delta']:+g})")
            else:
                bits.append(f"{f} {c['before']}->{c['after']}")
        if len(changes) > 6:
            bits.append(f"+{len(changes) - 6} more")
        if witness_id:
            bits.append("witness reading")
        if evidence_id:
            bits.append("evidence linked")
        if revision_id:
            bits.append("reading revised")
        return "; ".join(bits) if bits else "no observable change"

    def last(self) -> Optional[DevelopmentEvent]:
        if not self.order:
            return None
        return self.events.get(self.order[-1])

    def format_last(self) -> str:
        ev = self.last()
        if ev is None:
            return "No development trace yet."
        lines = [f"Development [{ev.id}] (turn {ev.turn}, source={ev.source}): {ev.summary}"]
        if ev.experience_ids:
            lines.append("  experiences: " + ", ".join(ev.experience_ids))
        if ev.witness_id:
            lines.append(f"  witness: {ev.witness_id}")
        if ev.evidence_id:
            lines.append(f"  evidence: {ev.evidence_id}")
        if ev.revision_id:
            lines.append(f"  revision: {ev.revision_id}")
        for c in ev.changes:
            delta = f" delta={c['delta']:+g}" if "delta" in c else ""
            lines.append(f"  changed: {c['field']} {c['before']} -> {c['after']}{delta}")
        lines.append("  note: observable state effects, not a claim about causes or understanding.")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "events": {eid: asdict(ev) for eid, ev in self.events.items()},
            "order": list(self.order),
        }

    def from_dict(self, data: Dict[str, Any]) -> None:
        self.events.clear()
        self.order = []
        for eid, raw in (data.get("events") or {}).items():
            try:
                self.events[eid] = DevelopmentEvent(**raw)
            except Exception:
                continue
        order = data.get("order") or []
        self.order = [eid for eid in order if eid in self.events]
