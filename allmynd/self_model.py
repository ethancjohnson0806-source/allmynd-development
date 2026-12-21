"""Minimal identity/self-model record for current ALL MY'ND.

This is a descriptive record, not a claim of personhood or consciousness.
It stores explicit self-labels and small continuity markers so the mind can
carry "who this is called / how it identifies itself" across restarts without
making value ownership or autonomy claims.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


PROTECTED_IDENTITY_FIELDS = ("name", "self_labels", "pronouns")


@dataclass
class SelfModel:
    """Descriptive identity record (not personhood/consciousness)."""
    name: str = "ALL MY'ND"
    self_labels: List[str] = field(default_factory=lambda: ["mind", "process"])
    pronouns: str = "it/its"
    created_at: float = field(default_factory=time.time)
    updated_turn: int = 0
    notes: List[str] = field(default_factory=list)

    def set_name(self, name: str, turn: int = 0) -> str:
        name = " ".join(str(name).strip().split())
        if not name:
            raise ValueError("name cannot be empty")
        self.name = name[:80]
        self.updated_turn = int(turn)
        return self.name

    def add_label(self, label: str, turn: int = 0) -> str:
        label = " ".join(str(label).strip().split()).lower()
        if not label:
            raise ValueError("label cannot be empty")
        if label not in self.self_labels:
            self.self_labels.append(label[:40])
        self.updated_turn = int(turn)
        return label

    def set_pronouns(self, pronouns: str, turn: int = 0) -> str:
        pronouns = " ".join(str(pronouns).strip().split())
        if not pronouns:
            raise ValueError("pronouns cannot be empty")
        self.pronouns = pronouns[:40]
        self.updated_turn = int(turn)
        return self.pronouns

    def note(self, text: str, turn: int = 0) -> None:
        text = " ".join(str(text).strip().split())
        if not text:
            return
        self.notes.append(text[:200])
        self.notes = self.notes[-20:]
        self.updated_turn = int(turn)

    def status(self, node_id: str = "") -> str:
        labels = ", ".join(self.self_labels) if self.self_labels else "(none)"
        nid = f" node={node_id}" if node_id else ""
        return (f"Self: name={self.name!r} pronouns={self.pronouns} labels=[{labels}]{nid} "
                f"(descriptive record, not a personhood claim)")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def guarded_update(self, field: str, value: Any, turn: int = 0, source: str = "user") -> Any:
        """Explicit, narrow identity updates only. No silent/implicit overwrites.

        Protected identity fields may only be changed through explicit methods.
        Unknown fields are rejected.
        """
        f = str(field or "").strip().lower()
        if source not in ("user", "self_explicit"):
            raise ValueError("identity updates require explicit source")
        if f == "name":
            return self.set_name(str(value), turn=turn)
        if f == "pronouns":
            return self.set_pronouns(str(value), turn=turn)
        if f == "label":
            return self.add_label(str(value), turn=turn)
        if f == "note":
            self.note(str(value), turn=turn)
            return value
        if f in PROTECTED_IDENTITY_FIELDS:
            raise ValueError(f"protected identity field requires explicit setter: {f}")
        raise ValueError(f"unknown identity field: {field}")

    def from_dict(self, data: Dict[str, Any]) -> None:
        """Restore from saved state (load boundary), not an implicit live mutation."""
        if not isinstance(data, dict):
            return
        # Only known fields are restored; unknown fields ignored.
        self.name = str(data.get("name", self.name))[:80] or self.name
        labels = data.get("self_labels")
        if isinstance(labels, list):
            cleaned = []
            for x in labels:
                x = " ".join(str(x).strip().split()).lower()
                if x and x not in cleaned:
                    cleaned.append(x[:40])
            if cleaned:
                self.self_labels = cleaned
        self.pronouns = str(data.get("pronouns", self.pronouns))[:40] or self.pronouns
        try:
            self.created_at = float(data.get("created_at", self.created_at))
        except Exception:
            pass
        try:
            self.updated_turn = int(data.get("updated_turn", self.updated_turn))
        except Exception:
            pass
        notes = data.get("notes")
        if isinstance(notes, list):
            self.notes = [" ".join(str(n).strip().split())[:200] for n in notes if str(n).strip()][-20:]
