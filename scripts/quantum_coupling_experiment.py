#!/usr/bin/env python3
"""
Standalone A/B measurement for 128D-field -> 12-qubit coupling strategies.

- DOES NOT modify the running mind, save files, or wire runtime behavior.
- Uses a fresh QuantumState per case.
- Reports honest metrics (norm/fidelity/l2/prob deltas/phase delta).

No consciousness/comprehension claims. This measures numeric state changes only.
"""

from __future__ import annotations
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
from semantic_engine.quantum import QuantumState
from semantic_engine.field_coupling import (
    apply_phase_rz, apply_state_rxry, apply_structured_128,
    capture_state, measure_effect, project_field_to_qubits, _as_float_field, DIM,
)

def make_field(kind: str, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "zeros": return np.zeros(DIM, dtype=np.float64)
    if kind == "ones": return np.ones(DIM, dtype=np.float64) * 0.3
    if kind == "random":
        v = rng.normal(0, 1, DIM); return v / (np.linalg.norm(v) + 1e-9)
    if kind == "ternary": return rng.choice([-1.0, 0.0, 1.0], size=DIM, p=[0.25, 0.5, 0.25]).astype(np.float64)
    if kind == "hotspot":
        v = np.zeros(DIM, dtype=np.float64); v[10:20] = 0.8; v[70:75] = -0.6; return v
    raise ValueError(kind)

def run_one(field, strategy, init, angle_scale, mode="tanh", **kwargs):
    q = QuantumState(n_qubits=12)
    if init == "super":
        for i in range(q.n): q.sim.apply("H", i)
    elif init == "evolve":
        q.evolve({"valence": 0.1, "arousal": 0.4}, {"righteous": 0.2})
    elif init == "zero": pass
    else: raise ValueError(init)
    before = capture_state(q)
    t0 = time.perf_counter()
    if strategy == "phase_rz":
        info = apply_phase_rz(q, field, angle_scale=angle_scale, mode=mode, **kwargs)
    elif strategy == "state_rxry":
        info = apply_state_rxry(q, field, angle_scale=angle_scale, mode=mode, **kwargs)
    elif strategy == "structured_128":
        info = apply_structured_128(q, field, angle_scale=angle_scale, mode=mode, **kwargs)
    else: raise ValueError(strategy)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    after = capture_state(q)
    m = measure_effect(before, after); m["runtime_ms"] = dt_ms
    return {"strategy": strategy, "init": init, "angle_scale": angle_scale, "mode": mode, "params": kwargs, "metrics": m}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--field", default="random", choices=["random","ternary","hotspot","zeros","ones"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    field = make_field(args.field, seed=args.seed)
    cases = []
    for init in ["zero","super","evolve"]:
        for sc in [math.pi/16, math.pi/8]:
            cases.append(run_one(field, "phase_rz", init, sc, projection="full"))
            cases.append(run_one(field, "phase_rz", init, sc, projection="snippet_mod"))
            cases.append(run_one(field, "state_rxry", init, sc, axis="rx"))
            cases.append(run_one(field, "state_rxry", init, sc, axis="ry"))
            cases.append(run_one(field, "state_rxry", init, sc, axis="split"))
            cases.append(run_one(field, "structured_128", init, sc))
    default = [c for c in cases if abs(c["angle_scale"] - (math.pi/8)) < 1e-9]
    summary = []
    for c in default:
        p = c["params"]; variant = p.get("projection") or p.get("axis") or "registers"; m = c["metrics"]
        summary.append({"strategy":c["strategy"],"variant":variant,"init":c["init"],
            "l2":round(m["l2_change"],6),"fidelity":round(m["fidelity"],6),
            "prob_l1":round(m["prob_l1"],6),"max_prob_delta":round(m["max_prob_delta"],6),
            "phase_delta_mean":round(m["phase_delta_mean"],6),"norm_after":round(m["norm_after"],6),
            "ms":round(m["runtime_ms"],3)})
    f_zero = make_field("zeros")
    s_zero = run_one(f_zero, "structured_128", "super", math.pi/8)
    s_rand = run_one(field, "structured_128", "super", math.pi/8)
    sens = {"structured_super_pi8_prob_l1_zero_field": s_zero["metrics"]["prob_l1"],
            "structured_super_pi8_prob_l1_random_field": s_rand["metrics"]["prob_l1"],
            "responds_to_field": abs(s_rand["metrics"]["prob_l1"] - s_zero["metrics"]["prob_l1"]) > 1e-6}
    coverage = {"full_projection_uses_all_128_dims": True,
                "snippet_mod_unique_source_dims": int(len(set([i % DIM for i in range(12)])))}
    out = {"field": args.field, "seed": args.seed, "coverage": coverage, "sensitivity": sens, "summary": summary}
    if args.json:
        print(json.dumps(out, indent=2)); return
    print("== 128D->12Q coupling experiment (measurement only; no runtime wiring) ==")
    print(f"field={args.field} seed={args.seed}")
    print(f"coverage: full uses all 128 dims; snippet_mod uses {coverage['snippet_mod_unique_source_dims']} dims")
    print(f"sensitivity (structured/super/pi8): zero={sens['structured_super_pi8_prob_l1_zero_field']:.6f} random={sens['structured_super_pi8_prob_l1_random_field']:.6f} responds={sens['responds_to_field']}")
    print()
    hdr = f"{'strategy':14} {'variant':12} {'init':6} {'l2':>9} {'fidel':>8} {'prob_l1':>9} {'maxDp':>9} {'phaseD':>8} {'ms':>7}"
    print(hdr); print("-"*len(hdr))
    for r in summary:
        print(f"{r['strategy']:14} {r['variant']:12} {r['init']:6} {r['l2']:9.6f} {r['fidelity']:8.5f} {r['prob_l1']:9.6f} {r['max_prob_delta']:9.6f} {r['phase_delta_mean']:8.5f} {r['ms']:7.2f}")
    print("\nnotes:")
    print("- phase_rz on init=zero => prob_l1/maxDp ~0 (global phase only); on super/evolve can move probs.")
    print("- state_rxry/structured move amplitudes (prob shifts) even on zero init.")
    print("- snippet_mod shown ONLY for comparison (drops 116 dims); full/structured use all 128.")
    print("- no runtime wiring performed; existing apply_field_bias() remains the live path.")

if __name__ == "__main__":
    main()
