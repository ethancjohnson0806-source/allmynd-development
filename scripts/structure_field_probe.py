#!/usr/bin/env python3
"""Read-only probe for the experimental structure->field mapper.

Kimi-inspired idea: map structural continuity/intention info to 128D field.
This measures the mapper's properties on a SAVE COPY; it does NOT wire it into
runtime and makes no comprehension/consciousness/goal-autonomy claims.

Key question: does structure add prompt-distinguishing signal for the measured
bottleneck? Structure is derived from mind state (not prompt), so it is
expected to be constant across prompts for the same save snapshot.
"""

from __future__ import annotations

import argparse, json, os, random, shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
import sys; sys.path.insert(0, ROOT)

from allmynd.mind import AllMynd
from allmynd.structure_field import continuity_structure_vector

PROMPTS = [
    "I am scared and alone tonight.",
    "I am safe and warm tonight.",
    "what is the value of autonomy?",
    "what is presence?",
    "Take my hand.",
    "Leave me alone.",
    "hello again.",
    "goodbye forever.",
]


def cos(a, b):
    na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default=os.path.expanduser("~/downloads/allmynd_v1.json"))
    ap.add_argument("--outdir", default="/data/data/com.termux/files/usr/tmp/opencode/structure_probe")
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    tmp = os.path.join(args.outdir, "seed_copy.json")
    shutil.copy2(args.save, tmp)

    # Structure vector from the same save state (prompt-independent by design).
    m = AllMynd(); m.load(tmp)
    struct = continuity_structure_vector(m)

    rows = []
    for i, p in enumerate(PROMPTS):
        random.seed(args.seed + i); np.random.seed(args.seed + i)
        mm = AllMynd(); mm.load(tmp)
        mm.generate_response(p)  # mutates copy only
        inp = np.array(mm._last_input_field, dtype=np.float32) if mm._last_input_field is not None else np.zeros(128, dtype=np.float32)
        mixed = inp + 0.15 * struct
        n = float(np.linalg.norm(mixed)); mixed = mixed / n if n > 1e-9 else mixed
        rows.append({
            "prompt": p,
            "input_norm": float(np.linalg.norm(inp)),
            "cos_input_struct": cos(inp, struct),
            "cos_input_mixed": cos(inp, mixed),
        })

    # cross-prompt cosine of input fields (shows prompt signal exists in input)
    inp_vecs = []
    for i, p in enumerate(PROMPTS):
        random.seed(args.seed + i); np.random.seed(args.seed + i)
        mm = AllMynd(); mm.load(tmp)
        mm.generate_response(p)
        inp_vecs.append(np.array(mm._last_input_field, dtype=np.float32))
    cross = [cos(a,b) for i,a in enumerate(inp_vecs) for b in inp_vecs[i+1:]]
    mixed_vecs = []
    for inp in inp_vecs:
        v = inp + 0.15 * struct; n=float(np.linalg.norm(v)); mixed_vecs.append(v/n if n>1e-9 else v)
    cross_mixed = [cos(a,b) for i,a in enumerate(mixed_vecs) for b in mixed_vecs[i+1:]]

    report = {
        "n_prompts": len(PROMPTS),
        "struct_norm": float(np.linalg.norm(struct)),
        "struct_nonzero_dims": int(np.sum(np.abs(struct) > 1e-6)),
        "struct_prompt_independent_by_design": True,
        "input_cross_cos_mean": float(np.mean(cross)),
        "input_plus_struct_cross_cos_mean": float(np.mean(cross_mixed)),
        "delta_cross_cos_mean": float(np.mean(cross_mixed) - np.mean(cross)),
        "rows": rows,
        "note": (
            "Structure vector is derived from save-state continuity/intention metadata, not the prompt. "
            "Adding a constant structure vector to per-prompt input fields makes them slightly MORE similar "
            "(cross-prompt cosine rises), so it does not add prompt-distinguishing signal for the measured bottleneck. "
            "This does not rule out other uses, but it is not evidence for wiring into runtime generation."
        ),
    }
    with open(os.path.join(args.outdir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}, indent=2))
    for r in rows:
        print(f"- {r['prompt'][:45]:45s} cos(input,struct)={r['cos_input_struct']:+.3f}")

if __name__ == "__main__":
    main()
