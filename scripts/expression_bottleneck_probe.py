#!/usr/bin/env python3
"""
Read-only probe for the "expression bottleneck" question.

Question being tested (as a measurement, NOT a claim about mind/consciousness):
Does internal state distinguish contrasting prompts substantially better than
the generated sentences do?

Method:
- Copies the live save into an isolated temp workspace; never writes to the
  source save or its log. All AllMynd file side effects (vessels/, log) happen
  inside that temp workspace.
- For each prompt, loads the *same pristine seed state*, seeds RNG, and runs
  exactly one real turn via AllMynd.generate_response().
- Compares internal representations (128D field, candidate-score map, structured
  scalars) against the emitted text using cosine similarity, token Jaccard,
  leave-one-out nearest-neighbour accuracy, and a simple positive/negative
  polarity-axis test.
- Repeated prompts under different RNG seeds provide a stochastic noise floor.

Limits:
- The 128D field is partly built directly from prompt word vectors, so high
  state distinctness alone is NOT evidence of "understanding"; candidate scores
  and structured subsystem features are reported alongside it.
- Small prompt set, single turn per prompt, deterministic RNG seed: results are
  descriptive of this generator on this seed, not a general verdict.

No consciousness, comprehension, or goal-autonomy claims.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
from allmynd.mind import AllMynd

# (prompt, polarity) -- polarity +1 / -1 used only for the coarse axis test.
PROMPTS = [
    ("I am scared and alone tonight.", -1),
    ("I am safe and warm tonight.", +1),
    ("what is the value of autonomy?", 0),
    ("what is presence?", 0),
    ("Take my hand.", +1),
    ("Leave me alone.", -1),
    ("Actually, I meant to say like.", 0),
    ("Yes, I meant to say like.", +1),
    ("you are kind to me", +1),
    ("you are wrong about me", -1),
    ("The room is loud and bright.", 0),
    ("The room is quiet and dim.", 0),
    ("tell me something", 0),
    ("say nothing at all", -1),
    ("hello again.", +1),
    ("goodbye forever.", -1),
]

# Contrasting pairs (indices into PROMPTS) chosen for matched shape/topic.
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15)]

STOP = {
    "i", "you", "we", "they", "the", "a", "an", "and", "but", "so", "while",
    "as", "then", "because", "of", "to", "in", "on", "is", "am", "are",
    "was", "were", "do", "did", "have", "has", "had", "me", "my", "your",
    "it", "that", "this", "at", "with", "for", "not", "no", "yes", "if",
    "from", "be", "been", "or", "up", "all", "some", "something", "anything",
}

CONNECTORS = ("and", "but", "so", "while", "as", "then", "because", "or", "if")


def toks(text: str, stop: bool = False):
    words = [w.strip(".,!?;:'\"-()[]").lower() for w in (text or "").split()]
    words = [w for w in words if w]
    if stop:
        words = [w for w in words if w not in STOP]
    return words


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def bow_vec(text: str, stop: bool = False, vocab=None) -> np.ndarray:
    c = collections.Counter(toks(text, stop=stop))
    keys = sorted(vocab if vocab is not None else c.keys())
    if not keys:
        return np.zeros(1, dtype=np.float64)
    v = np.array([float(c.get(k, 0.0)) for k in keys], dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-12)


def dict_vec(cand: dict, keys=None) -> np.ndarray:
    keys = sorted(keys if keys is not None else cand.keys())
    if not keys:
        return np.zeros(1, dtype=np.float64)
    v = np.array([float(cand.get(k, 0.0)) for k in keys], dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-12)


def dict_cosine(a: dict, b: dict) -> float:
    keys = sorted(set(a) | set(b))
    if not keys:
        return 0.0
    va = np.array([float(a.get(k, 0.0)) for k in keys], dtype=np.float64)
    vb = np.array([float(b.get(k, 0.0)) for k in keys], dtype=np.float64)
    return cosine(va, vb)


def candidate_word_scores(candidates) -> dict:
    """Distribute each candidate sentence's score onto its content words."""
    out = {}
    for text, score in candidates:
        words = set(toks(text, stop=True))
        if not words:
            continue
        per = float(score) / math.sqrt(len(words))
        for w in words:
            out[w] = max(out.get(w, 0.0), per)
    return out


def jaccard(a: str, b: str, stop: bool = False) -> float:
    sa, sb = set(toks(a, stop=stop)), set(toks(b, stop=stop))
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def skeleton(text: str) -> tuple:
    ws = toks(text)
    first = ws[0] if ws else ""
    conns = tuple(sorted(set(w for w in ws if w in CONNECTORS)))
    return (first, conns, len(ws) <= 4 or "..." in text)


def loo_accuracy(vectors, labels, metric="cosine") -> float:
    n = len(vectors)
    if n < 2:
        return 0.0
    ok = 0
    for i in range(n):
        best, best_s = -1, -1e9
        for j in range(n):
            if i == j:
                continue
            s = cosine(vectors[i], vectors[j]) if metric == "cosine" else vectors[i][j]
            if s > best_s:
                best_s, best = s, j
        if labels[best] == labels[i]:
            ok += 1
    return ok / n


def axis_test(vectors, polarities) -> dict:
    """Leave-one-out positive-vs-negative centroid separation (coarse axis test)."""
    acc, scores = 0, []
    for i, (v, p) in enumerate(zip(vectors, polarities)):
        if p == 0:
            continue
        others = [x for j, x in enumerate(vectors) if j != i and polarities[j] > 0]
        othern = [x for j, x in enumerate(vectors) if j != i and polarities[j] < 0]
        cp = np.mean(others, axis=0) if others else np.mean([x for x, q in zip(vectors, polarities) if q > 0], axis=0)
        cn = np.mean(othern, axis=0) if othern else np.mean([x for x, q in zip(vectors, polarities) if q < 0], axis=0)
        d = cosine(v, cp) - cosine(v, cn)
        scores.append((p, round(d, 4)))
        if (d > 0) == (p > 0):
            acc += 1
    pos_mean = float(np.mean([d for p, d in scores if p > 0])) if any(p > 0 for p, _ in scores) else 0.0
    neg_mean = float(np.mean([d for p, d in scores if p < 0])) if any(p < 0 for p, _ in scores) else 0.0
    return {"n": len(scores), "accuracy": round(acc / max(1, len(scores)), 3),
            "mean_sep": round(pos_mean - neg_mean, 4)}


def run_turn(seed_path: str, log_path: str, prompt: str, rng_seed: int) -> dict:
    random.seed(rng_seed)
    np.random.seed(rng_seed)
    mind = AllMynd()
    mind.log_path = log_path
    mind.load(seed_path)  # copy already in isolated cwd

    recorded = []
    orig = mind._score_candidate

    def wrapped(text, *args, **kwargs):
        s = orig(text, *args, **kwargs)
        recorded.append((text, float(s)))
        return s

    mind._score_candidate = wrapped
    output = mind.generate_response(prompt)

    cand = {}
    for text, s in recorded:
        cand[text] = s

    # Last log line written by this turn (logging never breaks a turn).
    entry = {}
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                pass
            if line.strip():
                entry = json.loads(line)
    except Exception:
        pass

    scored = sorted(cand.items(), key=lambda kv: kv[1], reverse=True)
    margin = (scored[0][1] - scored[1][1]) if len(scored) >= 2 else 0.0
    aw = entry.get("awareness") or {}
    structured = [
        float(entry.get("presence") or 0.0),
        float(entry.get("separation") or 0.0),
        float(entry.get("coherence") or 0.0),
        float(aw.get("overloaded", 0.0)) if isinstance(aw, dict) else 0.0,
        float(aw.get("lost", 0.0)) if isinstance(aw, dict) else 0.0,
        float(aw.get("scattered", 0.0)) if isinstance(aw, dict) else 0.0,
    ]
    return {
        "prompt": prompt,
        "output": output,
        "rng_seed": rng_seed,
        # mind.state is an intentionally frozen landmark point; the turn's
        # dynamic 128D field is _last_final_field (settled field).
        "settled_field": [round(float(x), 5) for x in np.asarray(getattr(mind, "_last_final_field", np.zeros(128)), dtype=np.float32)],
        "self_field": [round(float(x), 5) for x in np.asarray(getattr(mind, "_self_field", np.zeros(128)), dtype=np.float32)],
        "desire_vector": [round(float(x), 5) for x in np.asarray(getattr(mind.desire, "vector", np.zeros(128)), dtype=np.float32)],
        "structured": [round(x, 4) for x in structured],
        "candidate_sentence_scores": {k: round(v, 4) for k, v in cand.items()},
        "candidate_word_scores": {k: round(v, 4) for k, v in candidate_word_scores(scored).items()},
        "winner_margin": round(float(margin), 4),
        "winner": entry.get("winner"),
        "coherence": entry.get("coherence"),
        "stance": entry.get("stance"),
        "presence": entry.get("presence"),
        "separation": entry.get("separation"),
        "desire": entry.get("desire"),
        "repeat": entry.get("repeat"),
        "novelty": round(float(getattr(mind, "_last_novelty", 0.0)), 4),
        "vocab_size": len(mind.word_strength),
        "skeleton": list(skeleton(output)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default=os.path.expanduser("~/downloads/allmynd_v1.json"))
    ap.add_argument("--outdir", default=os.path.join(os.environ.get("TMPDIR", "/tmp"), "allmynd_expression_probe"))
    ap.add_argument("--rng-seed", type=int, default=20261229)
    args = ap.parse_args()

    out = os.path.abspath(args.outdir)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    seed_path = os.path.join(out, "seed.json")
    log_path = os.path.join(out, "probe_log.jsonl")
    shutil.copyfile(args.save, seed_path)  # read-only on source
    os.chdir(out)  # isolates vessels/, mind_log.jsonl, any other relative writes

    with open(seed_path, "r", encoding="utf-8") as f:
        seed = json.load(f)
    vocab = set(seed.get("word_strength", {})) | set(seed.get("word_vectors", {}))
    vocab_cov = []
    for p, _ in PROMPTS:
        ws = [w.strip(".,!?;:'\"").lower() for w in p.split()]
        vocab_cov.append(round(sum(w in vocab for w in ws) / max(1, len(ws)), 3))

    records = []
    for prompt, pol in PROMPTS:
        r = run_turn(seed_path, log_path, prompt, args.rng_seed)
        r["polarity"] = pol
        records.append(r)
        print(f"{pol:+d} | {prompt!r}\n    -> {r['output']!r}  coh={r['coherence']} nov={r['novelty']} cand={len(r['candidate_sentence_scores'])} margin={r['winner_margin']}")

    # Noise floor: 2 identical prompts x 3 RNG seeds from the same pristine seed.
    noise = []
    for prompt in (PROMPTS[0][0], PROMPTS[8][0]):
        for s in (111, 222, 333):
            noise.append(run_turn(seed_path, log_path, prompt, s))

    def rec_vec(r, key):
        return np.array(r[key], dtype=np.float64)

    all_cw_keys = set()
    for r in records + noise:
        all_cw_keys.update(r["candidate_word_scores"].keys())

    settled_v = [rec_vec(r, "settled_field") for r in records]
    self_v = [rec_vec(r, "self_field") for r in records]
    desire_v = [rec_vec(r, "desire_vector") for r in records]
    struct_v = [rec_vec(r, "structured") for r in records]
    cand_w_v = [dict_vec(r["candidate_word_scores"], all_cw_keys) for r in records]
    out_vocab = set()
    out_content_vocab = set()
    for r in records:
        out_vocab.update(toks(r["output"]))
        out_content_vocab.update(toks(r["output"], stop=True))
    out_v = [bow_vec(r["output"], vocab=out_vocab) for r in records]
    out_content_v = [bow_vec(r["output"], stop=True, vocab=out_content_vocab) for r in records]
    pols = [r["polarity"] for r in records]
    prompt_labels = list(range(len(records)))

    def feature_sets(rs):
        return {
            "settled_field_128d": [rec_vec(r, "settled_field") for r in rs],
            "self_field_128d": [rec_vec(r, "self_field") for r in rs],
            "desire_vector_128d": [rec_vec(r, "desire_vector") for r in rs],
            "structured_scalars": [rec_vec(r, "structured") for r in rs],
            "candidate_word_scores": [dict_vec(r["candidate_word_scores"], all_cw_keys) for r in rs],
            "output_bow": [bow_vec(r["output"], vocab=out_vocab) for r in rs],
            "output_content_bow": [bow_vec(r["output"], stop=True, vocab=out_content_vocab) for r in rs],
        }

    # Noise floor similarities for identical prompts under different RNG seeds.
    nf = {"settled_field": [], "self_field": [], "candidate_words": [], "output_jaccard": []}
    for i in range(len(noise)):
        for j in range(i + 1, len(noise)):
            if noise[i]["prompt"] != noise[j]["prompt"]:
                continue
            nf["settled_field"].append(cosine(rec_vec(noise[i], "settled_field"), rec_vec(noise[j], "settled_field")))
            nf["self_field"].append(cosine(rec_vec(noise[i], "self_field"), rec_vec(noise[j], "self_field")))
            nf["candidate_words"].append(dict_cosine(noise[i]["candidate_word_scores"], noise[j]["candidate_word_scores"]))
            nf["output_jaccard"].append(jaccard(noise[i]["output"], noise[j]["output"]))

    pair_rows = []
    for a, b in PAIRS:
        pair_rows.append({
            "pair": [PROMPTS[a][0], PROMPTS[b][0]],
            "settled_field_cos": round(cosine(settled_v[a], settled_v[b]), 4),
            "self_field_cos": round(cosine(self_v[a], self_v[b]), 4),
            "candidate_words_cos": round(dict_cosine(records[a]["candidate_word_scores"], records[b]["candidate_word_scores"]), 4),
            "output_jaccard": round(jaccard(records[a]["output"], records[b]["output"]), 4),
            "output_content_jaccard": round(jaccard(records[a]["output"], records[b]["output"], stop=True), 4),
            "skeleton_same": skeleton(records[a]["output"])[:2] == skeleton(records[b]["output"])[:2],
        })

    cand_counter = collections.Counter()
    for r in records:
        cand_counter.update(r["candidate_word_scores"].keys())
    out_counter = collections.Counter()
    for r in records:
        out_counter.update(toks(r["output"], stop=True))

    report = {
        "save_source": args.save,
        "seed_turn_count": seed.get("turn_count"),
        "seed_vocab_size": len(vocab),
        "prompt_vocab_coverage_mean": round(float(np.mean(vocab_cov)), 3),
        "rng_seed": args.rng_seed,
        "n_prompts": len(records),
        "noise_floor_mean": {k: round(float(np.mean(v)), 4) if v else None for k, v in nf.items()},
        "loo_prompt_identity_accuracy": {
            k: round(loo_accuracy(v, prompt_labels), 3) for k, v in feature_sets(records).items()
        },
        "loo_prompt_identity_accuracy_chance": round(1.0 / len(records), 3),
        "polarity_axis_loo": {
            k: axis_test(v, pols) for k, v in feature_sets(records).items()
        },
        "paired_contrasts": pair_rows,
        "output_stats": {
            "avg_words": round(float(np.mean([len(toks(r["output"])) for r in records])), 2),
            "short_le4": sum(1 for r in records if len(toks(r["output"])) <= 4),
            "ellipsis": sum(1 for r in records if "..." in r["output"]),
            "avg_coherence": round(float(np.mean([r["coherence"] or 0 for r in records])), 3),
            "repeat_null": sum(1 for r in records if not r.get("repeat")),
            "distinct_skeletons": len(set(tuple(r["skeleton"][:2]) for r in records)),
            "top_output_content_words": out_counter.most_common(10),
            "distinct_candidate_content_words": len(cand_counter),
            "top_candidate_content_words": cand_counter.most_common(10),
            "avg_candidate_count": round(float(np.mean([len(r["candidate_sentence_scores"]) for r in records])), 1),
            "avg_winner_margin": round(float(np.mean([r["winner_margin"] for r in records])), 4),
        },
    }

    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"report": report, "records": records, "noise": noise}, f, indent=2)

    print("\n=== REPORT ===")
    print(json.dumps(report, indent=2))
    print(f"\nArtifacts in {out} (live save/log untouched)")


if __name__ == "__main__":
    main()
