"""fluency.py -- a seventh instinct: does this reply sound like language the
mind has actually HEARD?

The mind listens to the user's messages (and /teach text). For every sentence it
tallies which kinds of words follow which: a "kind" is the word itself if it is
a small function word (the, i, you, is...), else its part of speech (noun, verb,
adjective, adverb), else "?" for a word it cannot place. Nothing is authored:
what counts as normal word order is whatever it has heard.

A candidate reply is scored by how familiar its word-order is (mean log
probability, smoothed). The score is compared with the mind's own running
average, so it only ever ranks candidates relative to what is usual for it.
The weight starts at ZERO and grows only with how much language it has heard
(max 0.1 vs 1.0 for each of the five older instincts). Applies equally to every
candidate. Never touches memory or vocabulary; the table is learned only from
what it hears, never from what it says (so a scramble cannot teach itself).
"""
import json
import math
import re
import numpy as np
from allmynd.plan import _LAB

CAP = 0.1
HALF = 300.0        # sentences heard for the weight to reach half of CAP
WARM = 30
K = 0.5
START, END = "<s>", "</s>"
MAX_TPL = 300
# closed-class words kept as themselves (determiners, possessives, object pronouns)
CLOSED_EXTRA = {"her", "his", "its", "their", "our", "hers", "theirs", "ours", "mine", "yours",
                "them", "him", "us", "this", "that", "these", "those", "some", "any", "every"}
IRR_PAST = {"went", "saw", "made", "took", "came", "ate", "sat", "ran", "fell", "found", "told", "gave",
            "got", "had", "knew", "thought", "felt", "heard", "said", "held", "kept", "left", "brought",
            "bought", "began", "broke", "drank", "flew", "grew", "spoke", "stood", "swam", "wrote",
            "won", "woke", "sang", "slept", "lost", "met", "built", "sent", "spent", "sold", "drew",
            "wore", "forgot", "became", "hid", "bit", "rose", "shook", "threw", "taught", "caught",
            "led", "paid", "laid", "lit", "rang", "sank", "stole", "swung", "tore", "understood"}


def verb_form(w):
    """Surface form of a heard verb: base / third / ing / past."""
    w = w.lower()
    if w in IRR_PAST:
        return "past"
    if w.endswith("ing") and len(w) > 4:
        return "ing"
    if w.endswith("ed") and len(w) > 3:
        return "past"
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return "third"
    return "base"


def _strip(w):
    return "".join(c for c in w.lower() if c.isalpha() or c == "'")


class Fluency:
    def __init__(self):
        self.t = {}            # kind -> {next kind: count}
        self.tpl = {}          # "kind kind kind" -> times heard (whole sentence shapes)
        self.heard = 0
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.last = None

    def _kinds(self, tagger, toks, learn):
        tags = tagger.learn_sentence(toks) if learn else [tagger.tag(w) for w in toks]
        out = [START]
        for w, tg in zip(toks, tags):
            if _LAB.get(w) == "FUNC" or w in CLOSED_EXTRA:
                out.append(w)
            else:
                out.append(tg or tagger.tag(w) or "?")
        out.append(END)
        return out

    def _tokens(self, text):
        return [w for w in (_strip(x) for x in text.lower().split()) if w]

    def hear(self, mind, text):
        try:
            tagger = mind.plan_layer.tagger
            for sent in re.split(r"[.!?;\n]+", text or ""):
                toks = self._tokens(sent)
                if len(toks) < 2:
                    continue
                kinds = self._kinds(tagger, toks, True)
                for a, b in zip(kinds, kinds[1:]):
                    row = self.t.setdefault(a, {})
                    row[b] = row.get(b, 0) + 1
                shape = [("VERB~" + verb_form(t)) if k == "VERB" else k for k, t in zip(kinds[1:-1], toks)]
                if 3 <= len(shape) <= 10 and "?" not in shape:
                    key = "|".join(shape)
                    self.tpl[key] = self.tpl.get(key, 0) + 1
                    if len(self.tpl) > MAX_TPL:
                        drop = min(self.tpl, key=lambda k: self.tpl[k])
                        if drop != key:
                            del self.tpl[drop]
                self.heard += 1
        except Exception:
            pass

    def score_of(self, mind, text):
        toks = self._tokens(text)
        if len(toks) < 2 or not self.t:
            return None
        kinds = self._kinds(mind.plan_layer.tagger, toks, False)
        V = len(self.t) + 2
        tot = 0.0
        for a, b in zip(kinds, kinds[1:]):
            row = self.t.get(a, {})
            tot += math.log((row.get(b, 0) + K) / (sum(row.values()) + K * V))
        return tot / (len(kinds) - 1)

    def weight(self):
        return CAP * self.heard / (self.heard + HALF)

    def _z(self, f):
        if f is None or self.n < WARM:
            return 0.0
        sd = (self.m2 / max(self.n - 1, 1)) ** 0.5
        if sd < 1e-4:
            return 0.0
        return float(np.clip((f - self.mean) / sd, -2.0, 2.0))

    def _observe(self, f):
        if f is None:
            return
        self.n += 1
        d = f - self.mean
        self.mean += d / self.n
        self.m2 += d * (f - self.mean)

    def adjust(self, mind, candidates, scores):
        feats = [self.score_of(mind, t) for t, _ in candidates]
        W = self.weight()
        out = [s + (W * self._z(f)) / 5.0 for s, f in zip(scores, feats)]
        for f in feats:
            self._observe(f)
        self.last = {"w": round(W, 4), "scores": [None if f is None else round(f, 3) for f in feats]}
        return out

    def status(self):
        if self.heard < 1:
            return "Fluency: nothing heard yet, weight 0"
        return "Fluency: weight %.3f (from %d sentences heard, %d kinds of word order)" % (
            self.weight(), self.heard, sum(len(r) for r in self.t.values()))

    def to_json(self):
        return json.dumps({"t": self.t, "tpl": self.tpl, "heard": self.heard, "n": self.n,
                           "mean": self.mean, "m2": self.m2})

    def from_json(self, s):
        try:
            d = json.loads(s)
            self.t = {a: {b: int(c) for b, c in row.items()} for a, row in d["t"].items()}
            self.tpl = {k: int(c) for k, c in d.get("tpl", {}).items()}
            self.heard = int(d["heard"]); self.n = int(d["n"])
            self.mean = float(d["mean"]); self.m2 = float(d["m2"])
            return True
        except Exception:
            return False
