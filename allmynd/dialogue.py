"""dialogue.py -- a light sense of TURNS. Awareness only; nothing here steers.

Each real turn it notices three plain facts:
  * did you just ask a question?
  * was the mind's last line a question?
  * did you just answer one of its questions (its last line was a question and
    your message is not)?
These are only observed and counted. The mind can voice them as true
statements (see selfreport.py), as one extra candidate with no score bonus.
A question is a message ending in "?", or starting with what/why/how/who/when/
where/which. Nothing is written to memory, vocabulary or state.
"""
import re

WH = {"what", "why", "how", "who", "when", "where", "which"}


def is_question(text):
    t = (text or "").strip()
    if not t:
        return False
    if t.endswith("?"):
        return True
    words = re.findall(r"[a-z']+", t.lower())
    return len(words) >= 2 and words[0] in WH


class DialogueSense:
    def __init__(self):
        self.prev_reply = ""
        self.state = None
        self.you_asked = 0
        self.i_asked = 0
        self.answered = 0
        self.turns = 0

    def before_reply(self, mind, user_input):
        uq = is_question(user_input)
        mq = is_question(self.prev_reply)
        ans = bool(mq and not uq and (user_input or "").strip())
        self.state = {"you_asked": uq, "i_asked": mq, "answered": ans}
        self.turns += 1
        self.you_asked += 1 if uq else 0
        self.i_asked += 1 if mq else 0
        self.answered += 1 if ans else 0

    def after_reply(self, mind, user_input, response):
        if user_input == getattr(mind, "last_user_input", None):
            self.prev_reply = response or ""

    def status(self):
        if self.turns == 0:
            return "Dialogue: no turns yet"
        return "Dialogue: you asked %d, I asked %d, you answered %d of my questions (%d turns)" % (
            self.you_asked, self.i_asked, self.answered, self.turns)
