"""focus.py -- a SIXTH instinct the mind learns to weigh, like a habit.

"Focus" = how tightly the content words of a candidate reply sit together on
the mind's own map (mean pairwise cosine of their word vectors).

The weight on focus is NOT set by anyone. It is the sum of three small learned
weights, each starting at ZERO (so at first nothing changes):
  habit     -- grows when the reply the mind picked was also its most focused
               candidate more often than chance; shrinks if less often
  landing   -- grows when focused replies landed nearer the mind's own desire +
               heading than usual; shrinks if they landed farther
  reaction  -- grows when focused replies were followed by you reusing a word
               of the reply more than usual; shrinks if less
Every weight decays back toward zero each turn (so a signal that stops being
consistent is ignored) and is capped at +/-0.05 (the five older instincts weigh
1.0 each). Applies equally to every candidate. Nothing is written to memory.
"""
import json
import numpy as np
from allmynd.plan import _LAB

LR = 0.002
DECAY = 0.998
CAP = 0.05
WARM = 30          # observations before focus is compared at all
EMA = 0.02


def _strip(w):
    return "".join(c for c in w.lower() if c.isalpha() or c == "'")


class MapFocus:
    def __init__(self):
        self.w = {"habit": 0.0, "landing": 0.0, "reaction": 0.0}
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.land_ema = 0.0
        self.reuse_ema = 0.08
        self.turns = 0
        self._prev = None        # (z, reply content words) of the last spoken reply
        self.last = None         # last turn's numbers, for the log

    # ── the measurement ───────────────────────────────────────────────
    def _content(self, mind, text):
        out = []
        for raw in text.lower().split():
            w = _strip(raw)
            if len(w) > 2 and w in mind.word_vectors and _LAB.get(w) != "FUNC" and w not in out:
                out.append(w)
        return out

    def focus_of(self, mind, text):
        ws = self._content(mind, text)
        if len(ws) < 2:
            return None, ws
        V = np.array([mind.word_vectors[w] for w in ws], dtype=np.float64)
        nr = np.linalg.norm(V, axis=1)
        keep = nr > 1e-9
        if keep.sum() < 2:
            return None, ws
        V = V[keep] / nr[keep][:, None]
        S = V @ V.T
        k = len(V)
        return float((S.sum() - k) / (k * (k - 1))), ws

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

    def weight(self):
        return float(sum(self.w.values()))

    # ── used while choosing ───────────────────────────────────────────
    def adjust(self, mind, candidates, scores):
        """Return (adjusted scores, per-candidate raw focus). Equal rule for all."""
        feats = [self.focus_of(mind, t)[0] for t, _ in candidates]
        W = self.weight()
        if abs(W) < 1e-12:
            return list(scores), feats
        out = [s + (W * self._z(f)) / 5.0 for s, f in zip(scores, feats)]
        return out, feats

    # ── learning (real turns only) ────────────────────────────────────
    def learn_choice(self, mind, candidates, feats, chosen):
        try:
            for f in feats:
                self._observe(f)
            self.turns += 1
            text = candidates[chosen][0]
            fc = feats[chosen]
            zc = self._z(fc)
            n = len(candidates)
            valid = [f for f in feats if f is not None]
            rewards = {"habit": 0.0, "landing": 0.0}
            if fc is not None and len(valid) >= 2 and self.n >= WARM:
                rewards["habit"] = (1.0 if fc >= max(valid) else 0.0) - 1.0 / n
            ws = self._content(mind, text)
            land = None
            if ws:
                c = np.mean([mind.word_vectors[w] for w in ws], axis=0)
                aim = np.zeros_like(c, dtype=np.float64)
                for vec in (mind.desire.vector, mind.moral_compass.current_heading):
                    v = np.asarray(vec, dtype=np.float64)
                    nv = np.linalg.norm(v)
                    if nv > 0.1:
                        aim += v / nv
                na, nc = np.linalg.norm(aim), np.linalg.norm(c)
                if na > 1e-9 and nc > 1e-9:
                    land = float(np.dot(aim, c) / (na * nc))
            if land is not None:
                if self.turns > 5:
                    rewards["landing"] = (land - self.land_ema) * zc * 2.0
                self.land_ema += EMA * (land - self.land_ema) if self.turns > 1 else (land - self.land_ema)
            for k in self.w:
                self.w[k] *= DECAY
            self.w["habit"] += LR * rewards["habit"]
            self.w["landing"] += LR * rewards["landing"]
            self._clip()
            self._prev = (zc, ws)
            self.last = {"focus": None if fc is None else round(fc, 4), "z": round(zc, 3),
                         "weights": {k: round(v, 4) for k, v in self.w.items()}}
        except Exception:
            self._prev = None

    def learn_reaction(self, mind, user_words):
        """Called when the user's NEXT message arrives."""
        try:
            if self._prev is None:
                return
            zc, ws = self._prev
            self._prev = None
            if not ws:
                return
            uw = {_strip(w) for w in user_words}
            reused = 1.0 if (uw & set(ws)) else 0.0
            r = (reused - self.reuse_ema) * zc
            self.reuse_ema += EMA * (reused - self.reuse_ema)
            self.w["reaction"] += LR * r
            self._clip()
        except Exception:
            pass

    def _clip(self):
        for k in self.w:
            self.w[k] = float(np.clip(self.w[k], -CAP, CAP))

    # ── show / save ───────────────────────────────────────────────────
    def status(self):
        if self.n < WARM:
            return f"Map focus: learning ({self.n}/{WARM} replies seen), weight 0"
        return ("Map focus: weight %+.3f  (habit %+.3f, landing %+.3f, reaction %+.3f)"
                % (self.weight(), self.w["habit"], self.w["landing"], self.w["reaction"]))

    def to_json(self):
        return json.dumps({"w": self.w, "n": self.n, "mean": self.mean, "m2": self.m2,
                           "land_ema": self.land_ema, "reuse_ema": self.reuse_ema,
                           "turns": self.turns})

    def from_json(self, s):
        try:
            d = json.loads(s)
            for k in self.w:
                self.w[k] = float(np.clip(float(d["w"].get(k, 0.0)), -CAP, CAP))
            self.n = int(d["n"]); self.mean = float(d["mean"]); self.m2 = float(d["m2"])
            self.land_ema = float(d["land_ema"]); self.reuse_ema = float(d["reuse_ema"])
            self.turns = int(d["turns"])
            return True
        except Exception:
            return False
