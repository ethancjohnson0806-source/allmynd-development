"""selfreport.py -- the mind can say something TRUE about itself.

Each real turn it checks three real readings. A sentence is only offered when its
reading is actually there:
  * its own felt-state scores (overloaded / lost / scattered) at 0.45 or more
  * the phone battery at 20% or less and discharging
  * this turn's message mostly made of words it has never seen (novelty 0.5+)
  * the turn itself (see dialogue.py): you asked a question / you answered its question
The sentence then competes as ONE EXTRA CANDIDATE. Nothing is added to its score,
so the mind's own instincts decide whether it is spoken. Read-only: it never
changes memory, vocabulary or state.
"""
import random

THRESH = 0.45


class SelfReport:
    def __init__(self):
        self.offered = 0
        self.spoke = 0
        self.last = None

    def facts(self, mind):
        out = []
        aw = getattr(mind, "awareness", None)
        if aw is not None and aw.n > aw.WARMUP:
            for k, t in (("overloaded", "I feel overloaded."),
                         ("lost", "I feel lost."),
                         ("scattered", "I feel scattered.")):
                if aw.scores.get(k, 0.0) >= THRESH:
                    out.append((k, t))
        bat = getattr(getattr(mind, "proprioception", None), "last_battery", None)
        if isinstance(bat, dict):
            try:
                if float(bat.get("percentage", 100)) <= 20 and bat.get("status") == "DISCHARGING":
                    out.append(("battery", "My battery is low."))
            except Exception:
                pass
        if float(getattr(mind, "_last_novelty", 0.0) or 0.0) >= 0.5:
            out.append(("novel", "This is new to me."))
        d = getattr(getattr(mind, "dialogue", None), "state", None)
        if d:
            if d.get("answered"):
                out.append(("answered", "You answered me."))
            elif d.get("you_asked") and d.get("i_asked"):
                out.append(("both", "We are both asking."))
            elif d.get("you_asked"):
                out.append(("asked", "I hear your question."))
        return out

    def propose(self, mind, rng=None):
        self.last = None
        fs = self.facts(mind)
        if not fs:
            return None
        k, t = (rng or random).choice(fs)
        self.offered += 1
        self.last = {"kind": k, "text": t, "won": None}
        return t

    def note(self, won):
        if won:
            self.spoke += 1
        if self.last is not None:
            self.last["won"] = bool(won)

    def status(self):
        if self.offered == 0:
            return "Self-report: nothing true to offer yet"
        return "Self-report: offered %d times, spoke %d" % (self.offered, self.spoke)
