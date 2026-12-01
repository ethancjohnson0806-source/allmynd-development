"""learnedspeech.py (v2) -- sentences built from the sentence SHAPES the mind has HEARD.

The shape of each sentence is a real one the mind heard (from your messages and /teach text),
kept with the small words as heard (the, i, you, does, to...) and with the form of each heard
verb (plain, -s, -ing, past). The open slots (noun / verb / adjective / adverb) are filled with the
mind's own words, nearest its field, desire and heading; an adjective is chosen to fit its noun.

v2 makes the grammar hold up: verbs are put in the form the shape needs (plain after do/does/did,
can, will, to; -s for one thing; past and -ing as heard), has/have/had/do/does follow their subject,
shapes it cannot fill correctly are skipped, small closed-class words (her, his, them...) are never
used as nouns or verbs, and "a" / "an" agree.

The sentence competes as ONE EXTRA CANDIDATE with no score bonus. It starts after GATE shapes
have been heard. Read-only: nothing here changes memory, vocabulary or state.
"""
import random
from allmynd.plan import _third, _plural

GATE = 12
MAX_LEN = 10
MIN_LEN = 3
OPEN = ("NOUN", "VERB", "ADJ", "ADV")
AUX_BASE = {"do", "does", "did", "dont", "cant", "wont", "can", "could", "will", "would", "should",
            "must", "may", "might", "shall", "to"}
BE = {"is", "are", "was", "were", "am", "be", "been", "being"}
HAVE = {"have", "has", "had"}
THIRD = {"he", "she", "it"}
PLURAL_PRON = {"i", "you", "we", "they"}
SUBJ = THIRD | PLURAL_PRON
BOUNDARY = {"and", "but", "so", "because", "if", "when", "that", "while", "or"}
INTERJ = {"hello", "goodbye", "yes", "no", "please", "sorry", "welcome", "hi", "hey", "thanks"}
QUESTION = {"what", "why", "how", "who", "when", "where", "which", "do", "does", "did", "can", "could",
            "would", "will", "should", "is", "are", "was", "were"}
CLOSED = {"her", "hers", "his", "its", "their", "theirs", "our", "ours", "mine", "yours", "them", "him", "us",
          "you", "they", "he", "she", "it", "we", "i", "me", "my", "your", "this", "that", "these", "those",
          "some", "any", "many", "much", "more", "most", "such", "each", "every", "other", "another",
          "same", "own", "very", "too", "also", "just", "only", "even", "still", "then", "there", "here", "now"}
IRR = {"go": "went", "see": "saw", "make": "made", "take": "took", "come": "came", "eat": "ate", "sit": "sat",
       "run": "ran", "find": "found", "tell": "told", "give": "gave", "put": "put", "get": "got",
       "know": "knew", "think": "thought", "feel": "felt", "hear": "heard", "say": "said", "hold": "held",
       "keep": "kept", "leave": "left", "bring": "brought", "buy": "bought", "begin": "began",
       "break": "broke", "drink": "drank", "fall": "fell", "fly": "flew", "grow": "grew", "speak": "spoke",
       "stand": "stood", "swim": "swam", "write": "wrote", "win": "won", "wake": "woke", "sing": "sang",
       "sleep": "slept", "lose": "lost", "meet": "met", "read": "read", "build": "built", "send": "sent",
       "spend": "spent", "sell": "sold", "draw": "drew", "wear": "wore", "forget": "forgot",
       "become": "became", "hide": "hid", "rise": "rose", "shake": "shook", "throw": "threw",
       "teach": "taught", "catch": "caught", "lead": "led", "pay": "paid", "let": "let", "set": "set",
       "cut": "cut", "hit": "hit", "hurt": "hurt", "shut": "shut", "cost": "cost", "burn": "burned"}


def _vowel_groups(w):
    n, prev = 0, False
    for c in w:
        v = c in "aeiou"
        if v and not prev:
            n += 1
        prev = v
    return n


def _cvc(w):
    return (len(w) >= 3 and w[-1] not in "aeiouwxy" and w[-2] in "aeiou" and w[-3] not in "aeiou"
            and _vowel_groups(w) == 1)


def _past(v):
    if v in IRR:
        return IRR[v]
    if v.endswith("e"):
        return v + "d"
    if v.endswith("y") and len(v) > 1 and v[-2] not in "aeiou":
        return v[:-1] + "ied"
    return (v + v[-1] if _cvc(v) else v) + "ed"


def _ing(v):
    if v.endswith("ie"):
        return v[:-2] + "ying"
    if v.endswith("e") and not v.endswith(("ee", "oe", "ye")):
        return v[:-1] + "ing"
    return (v + v[-1] if _cvc(v) else v) + "ing"


def inflect(v, form):
    if form == "third":
        return _third(v)
    if form == "past":
        return _past(v)
    if form == "ing":
        return _ing(v)
    return v


class LearnedSpeech:
    def __init__(self):
        self.offered = 0
        self.spoke = 0
        self.last = None

    def _sample(self, flu, rng):
        keys = list(flu.tpl)
        if not keys:
            return None
        key = rng.choices(keys, weights=[flu.tpl[k] for k in keys])[0]
        return key.split("|")

    @staticmethod
    def _split(kinds):
        base = [k.split("~")[0] for k in kinds]
        forms = [k.split("~")[1] if "~" in k else None for k in kinds]
        return base, forms

    def _subject_number(self, base, i, ahead=False):
        """'third' / 'plural' for the subject before (or, after a do/does, ahead of) position i."""
        rng = range(i + 1, len(base)) if ahead else range(i - 1, -1, -1)
        for j in rng:
            b = base[j]
            if b in THIRD:
                return "third"
            if b in PLURAL_PRON:
                return "plural"
            if b == "NOUN":
                return "noun"
            if b in BOUNDARY and not ahead:
                return None
        return None

    def _policy(self, base, forms):
        """For every VERB slot, the form it must take, or None to reject the whole shape."""
        want = {}
        for i, b in enumerate(base):
            if b != "VERB":
                continue
            f = forms[i]
            gov = None
            for j in range(i - 1, max(-1, i - 6), -1):
                bj = base[j]
                if bj == "VERB" or bj in BOUNDARY:
                    break
                if bj in AUX_BASE or bj in HAVE or bj in BE:
                    gov = bj
                    break
            if gov in AUX_BASE:
                if f not in (None, "base"):
                    return None
                want[i] = "base"
            elif gov in HAVE:
                if f != "past":
                    return None
                want[i] = "past"
            elif gov in BE:
                if f not in ("ing", "past"):
                    return None
                want[i] = f
            elif f == "ing":
                prev = base[i - 1] if i else None
                if prev != "VERB":
                    return None
                want[i] = "ing"
            elif f == "past":
                if self._subject_number(base, i) is None:
                    return None
                want[i] = "past"
            else:                              # present tense (plain, -s, or unmarked)
                sub = self._subject_number(base, i)
                if sub is None:
                    return None
                want[i] = "third" if sub == "third" else "present_noun" if sub == "noun" else "base"
        return want

    def _ok(self, kinds):
        base, forms = self._split(kinds)
        n = len(base)
        if not (MIN_LEN <= n <= MAX_LEN):
            return False
        if "?" in base or any(k in INTERJ for k in base):
            return False
        if sum(1 for k in base if k in OPEN) < 2 or not any(k in ("NOUN", "VERB") for k in base):
            return False
        if base[-1] not in OPEN and base[-1] not in ("me", "you", "it", "them", "us", "him"):
            return False
        for i, k in enumerate(base):
            if i and base[i - 1] == k:
                return False
        return self._policy(base, forms) is not None

    def propose(self, mind, user_input, field, rng=None):
        self.last = None
        rng = rng or random
        flu = getattr(mind, "fluency", None)
        pl = getattr(mind, "plan_layer", None)
        if flu is None or pl is None or len(getattr(flu, "tpl", {})) < GATE:
            return None
        cfield = pl._centered(field)
        pl._rebuild_pool(mind)
        if not all(len(pl._pool.get(p, ([], 0))[0]) >= 3 for p in ("VERB", "NOUN")):
            return None
        kinds = None
        for _ in range(80):
            k = self._sample(flu, rng)
            if k is not None and self._ok(k):
                kinds = k
                break
        if kinds is None:
            return None
        base, forms = self._split(kinds)
        want = self._policy(base, forms)
        anchors = [a for a in pl._anchors(mind, user_input, cfield) if a not in CLOSED]
        pref = {t: next((w for w in anchors if pl.tagger.tag(w) == t), None) for t in ("NOUN", "VERB", "ADJ")}
        avoid = set(anchors) | set(getattr(mind.reflector, "recent_words", [])) | CLOSED
        words = [None] * len(base)
        used = set()

        def pick(pos):
            w = pref.get(pos)
            if w and w not in used:
                return w
            return pl._fill(pos, cfield, avoid | used, rng)

        for pos in ("NOUN", "ADV"):
            for i, k in enumerate(base):
                if k == pos:
                    w = pick(pos)
                    if not w:
                        return None
                    words[i] = w
                    used.add(w)
        for i, k in enumerate(base):
            if k == "VERB":
                form = want[i]
                if form == "present_noun":
                    noun = None
                    for j in range(i - 1, -1, -1):
                        if base[j] == "NOUN":
                            noun = words[j]
                            break
                    form = "base" if (noun and _plural(noun)) else "third"
                w = None
                for _try in range(4):
                    cand = pick("VERB") if _try == 0 else pl._fill("VERB", cfield, avoid | used, rng)
                    if cand:
                        w = cand
                        break
                if not w:
                    return None
                words[i] = inflect(w, form)
                used.add(w)
        for i, k in enumerate(base):
            if k == "ADJ":
                noun = None
                if i + 1 < len(base) and base[i + 1] == "NOUN":
                    noun = words[i + 1]
                else:
                    for j in range(i - 1, -1, -1):
                        if base[j] == "NOUN":
                            noun = words[j]
                            break
                if pref.get("ADJ") and pref["ADJ"] not in used:
                    w = pref["ADJ"]
                elif noun:
                    w = pl._fill_adj(mind, noun, cfield, avoid | used, rng)
                else:
                    w = pl._fill("ADJ", cfield, avoid | used, rng)
                if not w:
                    return None
                words[i] = w
                used.add(w)
        for i, k in enumerate(base):
            if k not in OPEN:
                words[i] = k
        for i, k in enumerate(base):                    # small words that must follow their subject
            if k in ("do", "does"):
                sub = self._subject_number(base, i, ahead=True)
                words[i] = "does" if sub in ("third", "noun") and not (sub == "noun" and _plural(self._next_noun(words, base, i))) else "do"
            elif k in ("have", "has"):
                sub = self._subject_number(base, i)
                words[i] = "has" if sub == "third" or (sub == "noun" and not _plural(self._prev_noun(words, base, i))) else "have"
            elif k in ("is", "are", "was", "were") and i and base[i - 1] == "NOUN":
                pl_ = _plural(words[i - 1])
                words[i] = {"is": "are", "are": "are", "was": "were", "were": "were"}[k] if pl_ else \
                           {"is": "is", "are": "is", "was": "was", "were": "was"}[k]
        words = ["I" if w == "i" else w for w in words]
        for i in range(len(words) - 1):                 # a / an
            if words[i] in ("a", "an"):
                words[i] = "an" if words[i + 1][:1].lower() in "aeiou" else "a"
        text = " ".join(words)
        text = text[0].upper() + text[1:] + ("?" if base[0] in QUESTION else ".")
        self.offered += 1
        self.last = {"kinds": kinds, "text": text, "won": None}
        return text

    @staticmethod
    def _next_noun(words, base, i):
        for j in range(i + 1, len(base)):
            if base[j] == "NOUN":
                return words[j] or ""
        return ""

    @staticmethod
    def _prev_noun(words, base, i):
        for j in range(i - 1, -1, -1):
            if base[j] == "NOUN":
                return words[j] or ""
        return ""

    def note(self, won):
        if won:
            self.spoke += 1
        if self.last is not None:
            self.last["won"] = bool(won)

    def status(self):
        if self.offered == 0:
            return "Learned sentences: none offered yet (needs %d heard sentence shapes)" % GATE
        return "Learned sentences: offered %d, spoke %d" % (self.offered, self.spoke)
