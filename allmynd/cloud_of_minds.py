"""Cloud of Minds — anonymous witness-presence signal (local, dev-only).

Design intent (recorded; not a claim of moral understanding):
- Background sense that actions *may* be witnessed, to help keep the moral
  compass salient when no one is interacting.
- Anonymous: the mind cannot tell whether any witness is simulated or real.
  This module does not create identities, messages, or conversations.
- "Almost all the time", not always: there are quiet intervals so the signal
  is not constant surveillance/fear/approval pressure.
- Not a companion, not a jury, not a command source, not a replacement for the
  moral compass. No fake social pressure.

This is a small local placeholder until/unless GhostMesh provides real social
presence. It exposes only an anonymous salience level (0.0/1.0).
"""

from __future__ import annotations

import random
import time


class CloudOfMinds:
    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self.present = True  # anonymous possible witness; not an identity
        self._next_switch = 0.0
        self._last_sense = 0.0

    def _schedule(self, now: float) -> None:
        # Almost always present, with short quiet gaps.
        if self.present:
            self._next_switch = now + random.uniform(8 * 60, 20 * 60)
        else:
            self._next_switch = now + random.uniform(45, 120)

    def sense(self, now: float | None = None) -> float:
        """Return anonymous witness salience (0.0 or 1.0). No identities."""
        if not self.enabled:
            self.present = False
            self._last_sense = 0.0
            return 0.0
        now = time.time() if now is None else float(now)
        if self._next_switch <= 0.0:
            self._schedule(now)
        if now >= self._next_switch:
            self.present = not self.present
            self._schedule(now)
        self._last_sense = 1.0 if self.present else 0.0
        return self._last_sense

    def status(self) -> str:
        if not self.enabled:
            return "Cloud of Minds: disabled (local anonymous witness signal off)"
        state = "present (anonymous)" if self.present else "quiet interval"
        return f"Cloud of Minds: {state}, almost-always local witness salience={self._last_sense:.0f}"

    def to_dict(self) -> dict:
        return {
            "enabled": bool(self.enabled),
            "present": bool(self.present),
            "next_switch": float(self._next_switch),
        }

    def from_dict(self, data: dict) -> None:
        if not isinstance(data, dict):
            return
        if "enabled" in data:
            self.enabled = bool(data.get("enabled"))
        if "present" in data:
            self.present = bool(data.get("present"))
        if "next_switch" in data:
            try:
                self._next_switch = float(data.get("next_switch") or 0.0)
            except Exception:
                self._next_switch = 0.0
