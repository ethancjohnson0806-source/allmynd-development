"""Experimental mapper: structural continuity/intention info -> 128D field.

Kimi-inspired idea (recorded, not validated as improvement):
map structural continuity/information to the field instead of only words.

This module is DEV-ONLY/EXPERIMENTAL. It is NOT wired into runtime by default.
It produces a small, bounded vector from observable continuity/intention state
so the effect can be measured before any use.

No comprehension/consciousness/goal-autonomy claims.
"""

from __future__ import annotations

import numpy as np

DIM = 128


def _bucket_vec(name: str, dim: int = DIM) -> np.ndarray:
    # Deterministic tiny hash projection; stable across runs.
    v = np.zeros(dim, dtype=np.float32)
    h = abs(hash(name))
    for i in range(6):
        idx = (h + i * 17) % dim
        sign = 1.0 if ((h >> i) & 1) == 0 else -1.0
        v[idx] += sign
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _add_scaled(out: np.ndarray, name: str, value: float) -> None:
    if not value:
        return
    out += _bucket_vec(name) * float(value)


def continuity_structure_vector(mind, dim: int = DIM) -> np.ndarray:
    """Map observable continuity/intention structure to a bounded 128D vector.

    Uses structure/metadata only (counts, statuses, reading types, uncertainty),
    not free-form semantic claims. Returns zeros when no structure exists.
    """
    out = np.zeros(dim, dtype=np.float32)
    c = getattr(mind, "continuity", None)
    if c is None:
        return out

    exps = list(getattr(c, "experiences", {}).values())
    interps = list(getattr(c, "interpretations", {}).values())
    evs = list(getattr(c, "evidence", {}).values())
    if not exps and not interps and not evs:
        return out

    # Volume (saturating, small)
    _add_scaled(out, "struct.experiences", min(1.0, len(exps) / 200.0))
    _add_scaled(out, "struct.interpretations", min(1.0, len(interps) / 100.0))
    _add_scaled(out, "struct.evidence", min(1.0, len(evs) / 100.0))

    # Source mix from recent experiences.
    recent = exps[-20:]
    total = max(1, len(recent))
    for src in ("user", "self", "autonomous", "mesh", "external"):
        n = sum(1 for e in recent if getattr(e, "source", "") == src)
        if n:
            _add_scaled(out, f"src.{src}", n / total)

    # Reading types / uncertainty from recent interpretations.
    recent_i = interps[-20:]
    for it in recent_i:
        rtype = (getattr(it, "reading_type", "") or "observation").strip().lower()
        _add_scaled(out, f"reading.{rtype}", 0.05)
        conf = float(getattr(it, "confidence", 0.0) or 0.0)
        unc = float(getattr(it, "uncertainty", 0.0) or 0.0)
        touches = int(getattr(it, "touch_count", 0) or 0)
        _add_scaled(out, "reading.confidence", 0.02 * max(0.0, min(1.0, conf)))
        _add_scaled(out, "reading.uncertainty", 0.02 * max(0.0, min(1.0, unc)))
        if touches:
            _add_scaled(out, "reading.touched", 0.02 * min(1.0, touches / 5.0))
        if getattr(it, "supersedes", None):
            _add_scaled(out, "reading.superseded_revision", 0.05)

    # Last witness state (if any).
    wid = getattr(mind, "_last_witness_id", None)
    if wid and wid in getattr(c, "interpretations", {}):
        last = c.interpretations[wid]
        _add_scaled(out, "witness.last_present", 0.15)
        _add_scaled(out, f"witness.last.{getattr(last,'reading_type','observation')}", 0.10)
        _add_scaled(out, "witness.last.uncertainty", 0.10 * max(0.0, min(1.0, float(getattr(last,'uncertainty',0.0) or 0.0))))

    # Intentions/actions (safety-relevant structure).
    il = getattr(mind, "intentions", None)
    if il is not None:
        items = list(getattr(il, "intentions", {}).values())
        active = [i for i in items if getattr(i, "status", "") in ("active", "paused", "proposed")]
        ambiguous = [i for i in active if getattr(i, "action_state", "") in ("started_unknown", "in_progress")]
        _add_scaled(out, "intent.active", min(1.0, len(active) / 5.0) * 0.2)
        _add_scaled(out, "intent.ambiguous_action", min(1.0, len(ambiguous) / 2.0) * 0.3)
        for it in active[:5]:
            _add_scaled(out, f"intent.status.{getattr(it,'status','unknown')}", 0.05)
            _add_scaled(out, f"intent.action.{getattr(it,'action_state','not_started')}", 0.05)

    n = float(np.linalg.norm(out))
    if n > 1e-8:
        out = out / n
    return out.astype(np.float32)
