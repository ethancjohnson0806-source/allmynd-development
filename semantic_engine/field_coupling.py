"""
Field-to-body coupling experiments (design/measurement only).

This module implements the three coupling strategies reviewed in
allmynd-ghostmesh-investigation/reviews/128D_FIELD_TO_12_QUBIT_BODY_COUPLING_REVIEW.md:

  1) phase_rz       - diagonal/phase coupling (RZ per qubit) over a 128->12 projection
  2) state_rxry     - state-changing coupling (RX/RY per qubit) over a 128->12 projection
  3) structured_128 - whole-field 128->12 structured projection into 3 named registers
                      (intention 0-3, attention 4-7, memory 8-11) with per-register role

IMPORTANT HONESTY / SAFETY NOTES (read before using):
- This is an EXPERIMENT module. It does NOT wire itself into the live mind.
- It is NOT applied by default and must NOT be double-applied with
  QuantumState.apply_field_bias() in a live runtime path unless a measured,
  documented decision says so.
- A valid gate application is not evidence of meaningful semantic coupling.
- "128D" refers to the 128-dim ternary/real field vector used in this codebase,
  NOT 128 qubits. The body here is the existing 12-qubit (4096-amplitude) state.
- No consciousness/comprehension/goal-autonomy claims.

All functions are pure w.r.t. the input field: they mutate only the passed
QuantumState/sim (caller should pass a copy for A/B measurement).
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from semantic_engine.quantum import QuantumState

DIM = 128
EPS = 1e-12
NUM_QUBITS = 12
REGISTERS = dict(QuantumState.REGISTERS)


def _as_float_field(field_state, dim: int = DIM) -> np.ndarray:
    """Coerce field to a finite float vector of length dim (pad/truncate)."""
    v = np.asarray(field_state, dtype=np.float64).reshape(-1)
    if v.size < dim:
        out = np.zeros(dim, dtype=np.float64)
        out[: v.size] = v
    else:
        out = v[:dim].astype(np.float64, copy=False)
    out = np.where(np.isfinite(out), out, 0.0)
    return out


def project_field_to_qubits(field_state, n_qubits: int = NUM_QUBITS, dim: int = DIM) -> np.ndarray:
    """Project a 128-d field into n_qubits scalar drives.

    Mapping (documented, full-field): split 128 dims into n_qubits contiguous
    blocks (as even as possible) and average each block. This uses ALL dims
    (unlike the snippet's i%len which effectively only read 0..11).

    Returns float64 array shape (n_qubits,)."""
    v = _as_float_field(field_state, dim=dim)
    # contiguous blocks covering all dims
    edges = np.linspace(0, dim, n_qubits + 1, dtype=int)
    drives = np.zeros(n_qubits, dtype=np.float64)
    for i in range(n_qubits):
        a, b = int(edges[i]), int(edges[i + 1])
        if b > a:
            drives[i] = float(np.mean(v[a:b]))
        else:
            drives[i] = 0.0
    return drives


def project_field_to_registers(field_state, dim: int = DIM) -> Dict[str, np.ndarray]:
    """Structured 128->12 projection preserving register meaning.

    Each 4-qubit register receives a projection of a dedicated 128-d view:
      - intention: raw field drive (what the field points toward)
      - attention: absolute salience (what is strong, regardless of sign)
      - memory:    local-contrast (edge/novelty-ish: difference from block mean)

    This is an explicit, documented choice (not a claim of semantic truth).
    Returns dict name -> (n,) float64 drives in register-qubit order.
    """
    v = _as_float_field(field_state, dim=dim)
    salience = np.abs(v)
    # local contrast: deviation from 8-dim neighborhood mean
    block = 8
    contrast = np.zeros_like(v)
    for i in range(0, dim, block):
        seg = v[i : i + block]
        contrast[i : i + block] = seg - float(np.mean(seg))
    views = {"intention": v, "attention": salience, "memory": contrast}
    out: Dict[str, np.ndarray] = {}
    for name, qubits in REGISTERS.items():
        n = len(qubits)
        view = views[name]
        out[name] = project_field_to_qubits(view, n_qubits=n, dim=dim)
    return out


def _angle_scale(drives: np.ndarray, angle_scale: float, mode: str) -> np.ndarray:
    """Map drives to rotation angles.

    mode:
      - 'tanh': angle = angle_scale * tanh(drive)   (bounded, smooth; default)
      - 'clip': angle = clip(drive, -1, 1) * angle_scale
      - 'raw' : angle = drive * angle_scale (caller responsible)
    """
    d = np.asarray(drives, dtype=np.float64)
    if mode == "tanh":
        return angle_scale * np.tanh(d)
    if mode == "clip":
        return np.clip(d, -1.0, 1.0) * angle_scale
    if mode == "raw":
        return d * angle_scale
    raise ValueError(f"unknown angle mode: {mode!r}")


def _apply_rotations(sim, gate: str, angles: Sequence[float], qubits: Sequence[int]):
    for angle, q in zip(angles, qubits):
        a = float(angle)
        if abs(a) <= EPS:
            continue
        sim.apply(gate, a, int(q))


def apply_phase_rz(q: QuantumState, field_state, angle_scale: float = (math.pi / 8),
                   mode: str = "tanh", projection: str = "full") -> Dict:
    """Strategy 1: phase coupling via RZ per qubit.

    projection:
      - 'full': 128->12 contiguous-block projection (uses ALL dims)  [recommended]
      - 'snippet_mod': dims [i % 128] for i in 0..11 (reproduces snippet defect; for comparison)

    Returns info dict (angles, projection used). Mutates q in place.
    """
    if projection == "snippet_mod":
        v = _as_float_field(field_state)
        drives = np.array([v[i % len(v)] for i in range(q.n)], dtype=np.float64)
    elif projection == "full":
        drives = project_field_to_qubits(field_state, n_qubits=q.n)
    else:
        raise ValueError(f"unknown projection: {projection!r}")
    angles = _angle_scale(drives, angle_scale, mode)
    _apply_rotations(q.sim, "RZ", angles, range(q.n))
    return {"strategy": "phase_rz", "projection": projection, "angles": angles.tolist()}


def apply_state_rxry(q: QuantumState, field_state, angle_scale: float = (math.pi / 8),
                     mode: str = "tanh", axis: str = "rx", projection: str = "full") -> Dict:
    """Strategy 2: state-changing coupling via RX or RY per qubit.

    axis: 'rx', 'ry', or 'split' (even qubits RX, odd RY) to mix axes.
    """
    if projection == "snippet_mod":
        v = _as_float_field(field_state)
        drives = np.array([v[i % len(v)] for i in range(q.n)], dtype=np.float64)
    elif projection == "full":
        drives = project_field_to_qubits(field_state, n_qubits=q.n)
    else:
        raise ValueError(f"unknown projection: {projection!r}")
    angles = _angle_scale(drives, angle_scale, mode)
    info_angles = []
    for i, (a, qubit) in enumerate(zip(angles, range(q.n))):
        gate = {"rx": "RX", "ry": "RY"}.get(axis)
        if axis == "split":
            gate = "RX" if (i % 2 == 0) else "RY"
        if gate is None:
            raise ValueError(f"unknown axis: {axis!r}")
        if abs(float(a)) > EPS:
            q.sim.apply(gate, float(a), int(qubit))
        info_angles.append({"qubit": int(qubit), "gate": gate, "angle": float(a)})
    return {"strategy": "state_rxry", "projection": projection, "axis": axis, "angles": info_angles}


def apply_structured_128(q: QuantumState, field_state, angle_scale: float = (math.pi / 8),
                         mode: str = "tanh") -> Dict:
    """Strategy 3: whole-field 128->12 structured coupling by register.

    - intention register (0-3): RY (state-changing, "leaning") driven by field value
    - attention register  (4-7): RZ (phase/salience) driven by |field|
    - memory register    (8-11): RX (state-changing, contrast) driven by local contrast

    Uses ALL 128 dims per register view (each view projected to 4 qubits).
    This is an explicit, documented experiment mapping; not a claim of correctness.
    """
    reg_drives = project_field_to_registers(field_state)
    plan = {
        "intention": "RY",
        "attention": "RZ",
        "memory": "RX",
    }
    detail = {}
    for name, qubits in REGISTERS.items():
        drives = reg_drives[name]
        angles = _angle_scale(drives, angle_scale, mode)
        gate = plan[name]
        qubits = list(qubits)
        _apply_rotations(q.sim, gate, angles, qubits)
        detail[name] = {"gate": gate, "qubits": qubits, "angles": angles.tolist()}
    return {"strategy": "structured_128", "registers": detail}


STRATEGIES = {
    "phase_rz": apply_phase_rz,
    "state_rxry": apply_state_rxry,
    "structured_128": apply_structured_128,
}


def apply_strategy(name: str, q: QuantumState, field_state, **kwargs) -> Dict:
    if name not in STRATEGIES:
        raise KeyError(f"unknown strategy {name!r}; known={sorted(STRATEGIES)}")
    return STRATEGIES[name](q, field_state, **kwargs)


def capture_state(q: QuantumState) -> np.ndarray:
    return np.array(q.sim.state, dtype=np.complex128, copy=True)


def measure_effect(before: np.ndarray, after: np.ndarray) -> Dict[str, float]:
    """Compute basic, honest metrics between two statevectors.

    Metrics:
      - norm_before/norm_after: should stay ~1.0 (renormalized gates)
      - l2_change: Euclidean distance between statevectors
      - fidelity: |<before|after>|^2 (1.0 = identical up to global phase => also 1.0;
                  but RZ on a basis eigenstate gives global phase: fidelity 1.0 AND
                  l2_change may be ~0 or nonzero depending on global phase representation;
                  we report both)
      - prob_l1: L1 distance between measurement-probability distributions
      - max_prob_delta: max absolute per-basis probability change
      - phase_delta_mean: mean absolute phase change on amplitudes with meaningful magnitude
    """
    b = np.asarray(before, dtype=np.complex128).reshape(-1)
    a = np.asarray(after, dtype=np.complex128).reshape(-1)
    if b.shape != a.shape:
        raise ValueError("state shapes differ")
    nb = float(np.linalg.norm(b))
    na = float(np.linalg.norm(a))
    inner = complex(np.vdot(b, a))  # <b|a>
    fidelity = float(abs(inner) ** 2 / ((nb * nb * na * na) + EPS))
    l2 = float(np.linalg.norm(a - b))
    pb = (np.abs(b) ** 2)
    pa = (np.abs(a) ** 2)
    # normalize probs defensively
    pb = pb / (pb.sum() + EPS)
    pa = pa / (pa.sum() + EPS)
    prob_l1 = float(np.sum(np.abs(pa - pb)))
    max_prob_delta = float(np.max(np.abs(pa - pb)))
    # phase delta where amplitude is meaningful
    mask = (np.abs(b) > 1e-6) & (np.abs(a) > 1e-6)
    if np.any(mask):
        phase_delta = np.angle(a[mask]) - np.angle(b[mask])
        # wrap to [-pi,pi]
        phase_delta = (phase_delta + math.pi) % (2 * math.pi) - math.pi
        phase_mean = float(np.mean(np.abs(phase_delta)))
    else:
        phase_mean = 0.0
    return {
        "norm_before": nb,
        "norm_after": na,
        "l2_change": l2,
        "fidelity": fidelity,
        "prob_l1": prob_l1,
        "max_prob_delta": max_prob_delta,
        "phase_delta_mean": phase_mean,
    }


def run_case(field_state, strategy: str, seed: int = 7,
             init: str = "zero", angle_scale: float = (math.pi / 8),
             mode: str = "tanh", **kwargs) -> Dict:
    """Run one A/B case on a fresh QuantumState and return metrics + info.

    init:
      - 'zero'  : |000..0> (default) — exposes that RZ is phase-only on basis eigenstate
      - 'super' : H on all qubits (uniform superposition) — exposes phase->prob effects
      - 'evolve': one evolve() pass with mild mood/tension to create interference
    """
    q = QuantumState(n_qubits=NUM_QUBITS)
    if init == "super":
        for i in range(q.n):
            q.sim.apply("H", i)
    elif init == "evolve":
        q.evolve({"valence": 0.1, "arousal": 0.4}, {"righteous": 0.2})
    elif init == "zero":
        pass
    else:
        raise ValueError(f"unknown init: {init!r}")
    before = capture_state(q)
    info = apply_strategy(strategy, q, field_state, angle_scale=angle_scale, mode=mode, **kwargs)
    after = capture_state(q)
    metrics = measure_effect(before, after)
    return {"strategy": strategy, "init": init, "angle_scale": angle_scale, "mode": mode,
            "info": info, "metrics": metrics}
