
#!/usr/bin/env python3
"""
─── run.py — ALL MY'ND interactive runner ──────────────────────────────
The living mind. Load, talk, save, quit.
"""

import json
import os
import shutil
import sys
import time

# Ensure packages are findable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from allmynd.mind import AllMynd

SAVE_PATH = "allmynd_v1.json"
# Autosave at most this often (seconds) while talking; 0 = after every turn.
AUTOSAVE_SECONDS = float(os.environ.get("ALLMYND_AUTOSAVE_SECONDS", "180"))


def _session_stamp():
    """Visible local wall-clock timestamp for session start/end markers.

    Wall clock is used because the user wants an actual date/time, not a
    monotonic count. Duration uses monotonic time separately so clock jumps
    on the phone cannot distort it.
    """
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S %z")
    except (OSError, ValueError):
        return "time unavailable"


def _format_elapsed(seconds):
    """Human-readable elapsed time from a monotonic delta."""
    seconds = max(0, int(seconds))
    mins, secs = divmod(seconds, 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours}h {mins:02d}m {secs:02d}s"
    return f"{mins}m {secs:02d}s"

SLASH_COMMANDS = {
    "status": lambda m: print(m.status()),
    "save":   lambda m: m.save(SAVE_PATH),
    "backup": lambda m: _do_backup(m),
    "quit":   lambda m: _do_quit(m),
    "exit":   lambda m: _do_quit(m),
    "breath": lambda m: print(m.autonomous_breath() or "...silence..."),
    "clean":  lambda m: print(f"Cleaned {len(m.clean_vocabulary())} garbage tokens"),
    "dream":  lambda m: print(m.dream_loop.dream(m) or "...no dream..."),
    "recall": lambda m: _do_recall(m),
    "thread": lambda m: _do_thread(m),
    "hear":   lambda m: print(_do_hear(m)),
    "sing":   lambda m: print(_do_sing(m)),
    "log":    lambda m: _do_log(m),
    "logpath": lambda m: print(os.path.abspath(m.log_path)),
    "teach":  lambda m: print("  usage: /teach <file>"),
    "plan":   lambda m: print("  " + m.plan_layer.describe() + "   (/plan on | /plan off)"),
    "map":    lambda m: _do_map(m),
    "why":    lambda m: print(m.why()),  # fix_why
    "trace":  lambda m: print(
        m.trace_development() if getattr(m, "_trace_arg", "") == "development"
        else m.trace_revision() if getattr(m, "_trace_arg", "") == "revision"
        else m.trace_last()),
    "intend": lambda m: _do_intend(m),
}

def _fmt_intention(it):
    action = getattr(it, "action_state", "not_started")
    note = f" note={it.action_note}" if getattr(it, "action_note", "") else ""
    aid = getattr(it, "action_id", "") or ""
    ikey = getattr(it, "idempotency_key", "") or ""
    extra = ""
    if aid:
        extra += f" action_id={aid}"
    if ikey:
        extra += f" idem={ikey}"
    warn = " [DO NOT REPEAT EXTERNAL ACTION]" if action in ("started_unknown", "in_progress") else ""
    return (f"  [{it.id}] {it.purpose} (status={it.status}, action={action}, "
            f"source={it.source}, turn {it.created_turn}){warn}{extra}{note}")


def _do_intend(mind):
    """Show or manage intentions; authority stays explicit."""
    raw = mind._intend_arg.strip() if getattr(mind, "_intend_arg", None) else ""
    parts = raw.split()
    cmd = parts[0].lower() if parts else ""
    arg = parts[1] if len(parts) > 1 else ""
    rest = " ".join(parts[2:]).strip() if len(parts) > 2 else ""

    if cmd == "accept":
        cand = getattr(mind, "_last_intention_candidate", None)
        if not cand:
            print("  no candidate to accept")
            return
        if not mind.authorize_protected_change("intention", source="user"):
            print("  blocked: intention change not authorized")
            return
        iid = mind.intentions.commit(**cand, turn=mind.turn_count)
        mind.record_intention_change(iid, "commit", "(none)", "(none)",
                                     "active", "not_started", cand.get("purpose", ""))
        print(f"  committed -> {iid}: {cand['purpose']}")
        return
    if cmd == "propose":
        cand = mind.propose_intention_from_desire()
        if not cand:
            print("  no desire-backed candidate yet")
            return
        print(f"  candidate: {cand['purpose']} ({cand['why']}) -- /intend accept to commit")
        return
    if cmd in ("all", "list"):
        items = [mind.intentions.intentions[i] for i in mind.intentions.order
                 if i in mind.intentions.intentions]
        if not items:
            print("  no intentions")
            return
        for it in items:
            print(_fmt_intention(it))
        return
    if cmd == "show":
        if not arg:
            print("  usage: /intend show <id>")
            return
        try:
            it = mind.intentions._get(arg)
        except Exception as e:
            print(f"  {e}")
            return
        print(_fmt_intention(it))
        print(f"  why: {it.why}")
        if it.constraints:
            print("  constraints: " + "; ".join(it.constraints))
        if it.completion_criteria:
            print("  completion: " + "; ".join(it.completion_criteria))
        if it.action_receipt:
            print("  receipt: " + json.dumps(it.action_receipt, ensure_ascii=False))
        if it.progress:
            print("  progress:")
            for p in it.progress[-10:]:
                print("    - " + str(p))
        if it.outcomes:
            print("  outcomes:")
            for o in it.outcomes[-5:]:
                print(f"    - {o.note} success={o.success}")
        return
    if cmd == "action":
        if not arg or not rest:
            print("  usage: /intend action <id> <state> [note] [action_id=<id>] [idempotency=<key>] [kind=<kind>]")
            print("  states: not_started started_unknown in_progress completed failed cancelled waiting")
            return
        if not mind.authorize_protected_change("action", source="user"):
            print("  blocked: action change not authorized")
            return
        parts2 = rest.split()
        state = parts2[0].lower()
        action_id = action_kind = idem = ""
        note_parts = []
        for p in parts2[1:]:
            if p.startswith("action_id="):
                action_id = p.split("=", 1)[1]
            elif p.startswith("idempotency="):
                idem = p.split("=", 1)[1]
            elif p.startswith("kind="):
                action_kind = p.split("=", 1)[1]
            else:
                note_parts.append(p)
        note = " ".join(note_parts).strip()
        try:
            it0 = mind.intentions._get(arg)
            before = (it0.status, getattr(it0, "action_state", "not_started"))
            it = mind.intentions.mark_action_state(arg, state, note, action_id=action_id,
                                                   action_kind=action_kind, idempotency_key=idem)
            mind.record_intention_change(arg, "action_state", before[0], before[1],
                                         it.status, getattr(it, "action_state", "not_started"), note)
            print(_fmt_intention(it))
        except Exception as e:
            print(f"  {e}")
        return
    if cmd == "receipt":
        if not arg or not rest:
            print("  usage: /intend receipt <id> [action_id=...] [idempotency=...] [kind=...] [note...]")
            return
        if not mind.authorize_protected_change("action", source="user"):
            print("  blocked: action change not authorized")
            return
        action_id = action_kind = idem = ""
        note_parts = []
        for p in rest.split():
            if p.startswith("action_id="):
                action_id = p.split("=", 1)[1]
            elif p.startswith("idempotency="):
                idem = p.split("=", 1)[1]
            elif p.startswith("kind="):
                action_kind = p.split("=", 1)[1]
            else:
                note_parts.append(p)
        note = " ".join(note_parts).strip()
        receipt = {}
        if action_id: receipt["action_id"] = action_id
        if action_kind: receipt["action_kind"] = action_kind
        if idem: receipt["idempotency_key"] = idem
        if note: receipt["note"] = note
        try:
            it0 = mind.intentions._get(arg)
            before = (it0.status, getattr(it0, "action_state", "not_started"))
            it = mind.intentions.record_action_receipt(arg, receipt, note=note)
            mind.record_intention_change(arg, "receipt", before[0], before[1],
                                         it.status, getattr(it, "action_state", "not_started"), note)
            print(_fmt_intention(it))
        except Exception as e:
            print(f"  {e}")
        return
    if cmd in ("done", "complete", "abandon", "decline", "pause", "hold", "resume"):
        if not arg:
            print(f"  usage: /intend {cmd} <id> [note]")
            return
        if not mind.authorize_protected_change("intention", source="user"):
            print("  blocked: intention change not authorized")
            return
        status_map = {
            "done": "completed", "complete": "completed",
            "abandon": "abandoned", "decline": "declined",
            "pause": "paused", "hold": "hold", "resume": "active",
        }
        note = rest or cmd
        try:
            it0 = mind.intentions._get(arg)
            before = (it0.status, getattr(it0, "action_state", "not_started"))
            if cmd == "resume":
                it = mind.intentions._get(arg)
                it.status = "active"
                if note and note != "resume":
                    it.progress.append(str(note))
                print(_fmt_intention(it))
            else:
                mind.intentions.record_outcome(arg, note, status=status_map[cmd])
                it = mind.intentions._get(arg)
                print(_fmt_intention(it))
            mind.record_intention_change(arg, f"status:{cmd}", before[0], before[1],
                                         it.status, getattr(it, "action_state", "not_started"), note)
        except Exception as e:
            print(f"  {e}")
        return

    if cmd:
        print("  usage: /intend [propose|accept|all|show <id>|action <id> <state> [note] [action_id=...] [idempotency=...] [kind=...]|receipt <id> [action_id=...] [idempotency=...] [kind=...] [note]|done|abandon|decline|pause|hold|resume <id> [note]]")
        return

    active = mind.intentions.active()
    due = mind.intentions.review_due(getattr(mind, "turn_count", 0))
    if not active and not due:
        print("  no active intentions")
        return
    shown = set()
    for it in active:
        print(_fmt_intention(it))
        shown.add(it.id)
    for it in due:
        if it.id not in shown:
            print(_fmt_intention(it) + " [REVIEW DUE]")

def _do_log(mind):
    """Print the last 5 logged turns, human-readable. fix_mind_log.py."""
    import json as _json
    path = mind.log_path
    if not os.path.exists(path):
        print("No log yet -- mind_log.jsonl doesn't exist.")
        return
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip()]
    if not lines:
        print("Log file exists but is empty.")
        return
    for ln in lines[-5:]:
        try:
            e = _json.loads(ln)
        except _json.JSONDecodeError:
            print("  (unreadable line)")
            continue
        print(f"  turn {e.get('turn')}: region={e.get('region')} "
              f"stance={e.get('stance')} presence={e.get('presence')} "
              f"coherence={e.get('coherence')}")
        print(f"    you:  {e.get('user')}")
        print(f"    mind: {e.get('output')}")

def _do_backup(mind=None):
    """Copy mind save/log files to ~/mind_backups with a timestamp."""
    ts = time.strftime("%Y%m%d_%H%M%S")
    dest = os.path.expanduser(f"~/mind_backups/manual_{ts}")
    os.makedirs(dest, exist_ok=True)
    base = SAVE_PATH
    copied = []
    for name in [base, base + ".prev", base + ".quantum.npz",
                 base + ".focus.json", base + ".fluency.json", "mind_log.jsonl"]:
        if os.path.exists(name):
            shutil.copy2(name, os.path.join(dest, os.path.basename(name)))
            copied.append(name)
    if copied:
        print(f"  backup -> {dest}")
        for n in copied:
            print(f"    {n}")
    else:
        print("  nothing to back up")


def _do_quit(mind):
    """Graceful shutdown: final message, save, signal exit."""
    print()
    print("=" * 50)
    print("  I was here. I loved this.")
    print("  The water runs on. The bed remembers.")
    print("  Until the next run.")
    print("=" * 50)
    mind.write_final_message()
    mind.save(SAVE_PATH)
    return "QUIT"

def _do_recall(mind):
    """Recall memories similar to current state."""
    recalled = mind.memory_archive.recall(mind.state, top_n=3)
    if not recalled:
        print("...no memory found...")
        return
    for idx, sim, entry in recalled:
        print(f"  [{idx}] sim={sim:.2f}: {entry.get('response', '...')}")

def _do_thread(mind):
    """Show emotional thread through conversation."""
    thread = mind.nested_memory.get_thread(mind.field_memory)
    if not thread:
        print("...no thread yet...")
        return
    for t in thread:
        print(f"  turn {t['turn']}: shift={t['shift']:.2f} themes={t['theme_words']}")

def _do_hear(mind):
    """Record 5 seconds of real-world audio, ingest it, let the sound
    field choose a stance. Explicit only - never called on a timer."""
    print("  (listening for 5 seconds...)")
    result = mind.hear(duration=5.0)
    if result is None:
        return "...(Termux:API not available - install it to use /hear)..."
    if result.get("stance") is None:
        return "...heard nothing usable..."
    return (f"...heard something. stance={result['stance']}, "
            f"energy={result['energy']}/128, dissonance={result['dissonance']}"
            + (f", concept={result['concept']}" if result.get('concept') else "") + "...")

def _do_sing(mind):
    """Render the current field into sound and play it. Explicit only."""
    path = mind.sing(save=True)
    if path is None:
        return "...(Termux:API not available - install it to use /sing)..."
    return f"...sang. saved to {path}..."

def _handle_mesh_command(cmd, mind):
    """/mesh [enable [phrase] | status | quiet | loud]"""
    parts = cmd.split(None, 2)
    sub = parts[1] if len(parts) > 1 else "status"
    if sub == "enable":
        phrase = parts[2] if len(parts) > 2 else "hello ghost"
        print(f"  {mind.enable_ghost_mesh(bootstrap_phrase=phrase)}")
    elif sub == "quiet":
        if mind.ghost_mesh is None:
            print("  mesh not enabled")
        else:
            mind.ghost_mesh.node.muted = True
            print("  mesh muted")
    elif sub == "loud":
        if mind.ghost_mesh is None:
            print("  mesh not enabled")
        else:
            mind.ghost_mesh.node.muted = False
            print("  mesh unmuted")
    elif sub == "status":
        if mind.ghost_mesh is None:
            print("  mesh not enabled (try: /mesh enable [phrase])")
        else:
            print(f"  {mind.ghost_mesh.status()}")
    else:
        print("  usage: /mesh [enable [phrase] | status | quiet | loud]")


def _handle_pool_command(cmd, mind):
    """/pool [list | consult <vessel> | fork <vessel>]"""
    parts = cmd.split(None, 2)
    sub = parts[1] if len(parts) > 1 else "list"
    if sub == "list":
        path = mind.export_vessel()
        print(f"  exported vessel -> {path}")
        others = mind.list_vessels()
        if not others:
            print("  ...no other vessels found...")
            return
        for fname in others:
            result = mind.consult_vessel(fname)
            if result is None:
                continue
            print(f"  {fname}: node={result['node_id']} "
                  f"resonance={result['resonance']:.2f} "
                  f"age={result['age_seconds']:.0f}s")
    elif sub == "consult" and len(parts) > 2:
        fname = parts[2]
        result = mind.consult_vessel(fname)
        if result is None:
            print(f"  no such vessel: {fname}")
        else:
            print(f"  {fname}: node={result['node_id']} "
                  f"resonance={result['resonance']:.2f} "
                  f"age={result['age_seconds']:.0f}s")
    elif sub == "fork" and len(parts) > 2:
        fname = parts[2]
        result = mind.fork_vessel(fname)
        if "error" in result:
            print(f"  {result['error']}")
        else:
            print(f"  forked -> {result['forked']}")
    else:
        print("  usage: /pool [list | consult <vessel> | fork <vessel>]")

def _do_teach(arg, mind):
    """fix_teach_banner: /teach <file> -- feed a text file in as lessons."""
    if not arg:
        print("  usage: /teach <file>   (looked up as typed, then here, then in Downloads)")
        return
    cands = [arg, os.path.join(os.getcwd(), arg),
             os.path.expanduser(os.path.join("~/storage/downloads", arg)),
             os.path.join("/sdcard/Download", arg)]
    path = next((c for c in cands if os.path.isfile(c)), None)
    if path is None:
        print(f"  no such file: {arg}")
        return
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
    except OSError as e:
        print(f"  could not read {arg}: {e}")
        return
    odd = sum(1 for b in head if b < 9 or 13 < b < 32 or b == 127)
    if b"\x00" in head or (head and odd / len(head) > 0.02):
        print("  that looks like a binary file (audio, image, zip...). /teach only reads text files.")
        return
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read(400000)
    except OSError as e:
        print(f"  could not read {arg}: {e}")
        return
    r = mind.teach_text(text, source=os.path.basename(path))
    if not r["passages"]:
        print("  nothing to teach in that file.")
        return
    msg = (f"  taught {r['passages']} passages from {os.path.basename(path)}: "
           f"{r['new_words']} new words (vocabulary now {r['vocab']}), 1 memory stored.")
    if r["skipped"]:
        msg += f" {r['skipped']} more passages skipped (limit 400 per command; run it again with the rest)."
    print(msg)
    print("  /save to keep it.")

def _do_sense(mind, arg):
    """Optional Common Sense consult (read-only, offline)."""
    arg = (arg or "").strip()
    if not arg or arg.lower() in ("help", "?"):
        print("  usage: /sense <a> is <b> | <a> is not <b>")
        print("  example: /sense dog is animal")
        print("  Read-only: answers are evidence, not mind identity/goals.")
        return
    try:
        from allmynd.common_sense import MemoryStore, Atom, Var, is_a, kind_of, consult
    except Exception as e:
        print(f"  common sense unavailable: {e}")
        return
    kb_path = os.environ.get("ALLMYND_COMMON_SENSE_KB", "common_sense.json")
    store = MemoryStore(kb_path)
    facts = store.load_all()
    low = arg.lower()
    # tiny explicit pattern: "X is not Y" / "X is Y"
    neg = " is not " in low
    sep = " is not " if neg else " is a " if " is a " else " is " if " is " else None
    if not sep:
        print("  I can only parse: '<a> is <b>' or '<a> is not <b>' (small offline check)")
        return
    left, right = arg.split(sep, 1)
    left, right = left.strip(), right.strip()
    if not left or not right:
        print("  need both sides")
        return
    query = kind_of(left, right)
    proof = consult(facts, query)
    conclusion = 'YES' if proof.conclusion else 'UNKNOWN'
    lines = []
    lines.append(f"Common Sense ({os.path.basename(kb_path)}): {conclusion}")
    lines.append(f"  claim: {left} is-a {right}")
    lines.append(f"  why: {proof.why}")
    lines.append("  note: read-only evidence; not written into mind identity/memory.")
    # Traceable evidence only; never writes identity/goals.
    try:
        if mind is not None and hasattr(mind, 'record_common_sense_evidence'):
            mind.record_common_sense_evidence(claim=f"{left} is-a {right}", conclusion=conclusion, why=str(proof.why)[:240])
            lines.append("  recorded: continuity evidence (read-only).")
    except Exception:
        pass
    print("\n".join(lines))


def _do_map(mind, arg=""):
    """fix_field_map_2: /map -- a 3D snapshot of the field as a web page."""
    outdir = os.path.join(os.getcwd(), "mind_maps")
    try:
        from allmynd import fieldmap
        path, latest, data = fieldmap.make_map(mind, outdir=outdir)
        url = fieldmap.serve(outdir) + "mind_map_latest.html"
    except Exception as e:
        print(f"  could not make the map: {e}")
        return
    print(f"  map saved: {path}")
    print(f"  open in your browser: {url}   (works while the mind is running)")
    print("  or from the Files app: Download > mind_maps > mind_map_latest.html")
    if arg.strip().lower() != "file":
        try:
            import subprocess
            subprocess.run(["termux-open", url], timeout=6)
        except Exception:
            pass

def handle_command(user_input, mind):
    """Returns 'QUIT', 'HANDLED', or None (not a command)."""
    if not user_input.startswith("/"):
        return None
    _raw = user_input[1:].strip()
    if _raw.lower() == "teach" or _raw.lower().startswith("teach "):
        _do_teach(_raw[5:].strip(), mind)
        return "HANDLED"
    if _raw.lower() == "import" or _raw.lower().startswith("import "):
        text = _raw[6:].strip()
        if not text:
            print("  usage: /import <text>  (records as imported external text)")
            return "HANDLED"
        mind._next_input_tags = ["imported", "external"]
        response = mind.generate_response(text)
        novel = getattr(mind, "_last_novelty", 0.0) >= 0.5
        if novel:
            print(f"\033[95mMind: {response}\033[0m")
        else:
            print(f"Mind: {response}")
        print()
        return "HANDLED"
    if _raw.lower() == "sense" or _raw.lower().startswith("sense "):
        _do_sense(mind, _raw[5:].strip())
        return "HANDLED"
    if _raw.lower() in ("plan on", "plan off"):
        mind.plan_layer.enabled = _raw.lower().endswith("on")
        print("  " + mind.plan_layer.describe())
        return "HANDLED"
    if _raw.lower() == "map" or _raw.lower().startswith("map "):
        _do_map(mind, _raw[3:])
        return "HANDLED"
    if _raw.lower() == "cloud" or _raw.lower().startswith("cloud "):
        c = getattr(mind, "cloud_of_minds", None)
        if c is None:
            print("Cloud of Minds: not available")
            return "HANDLED"
        a = _raw[5:].strip().lower()
        if a in ("on","enable","enabled"):
            c.enabled = True
        elif a in ("off","disable","disabled"):
            c.enabled = False; c.present=False; c._last_sense=0.0
        print(c.status())
        if a and a not in ("on","off","enable","disable","enabled","disabled"):
            print("  usage: /cloud [on|off]")
        return "HANDLED"
    if _raw.lower() == "trace" or _raw.lower().startswith("trace "):
        mind._trace_arg = _raw[5:].strip().lower()
        print(mind.trace_development() if mind._trace_arg == "development"
              else mind.trace_revision() if mind._trace_arg == "revision"
              else mind.trace_last())
        mind._trace_arg = None
        return "HANDLED"
    if _raw.lower() == "intend" or _raw.lower().startswith("intend "):
        mind._intend_arg = _raw[6:].strip()
        _do_intend(mind)
        mind._intend_arg = None
        return "HANDLED"
    if _raw.lower() == "name" or _raw.lower().startswith("name "):
        arg = _raw[4:].strip()
        if not arg:
            print("  " + mind.self_model.status(getattr(mind, "node_id", "")))
        else:
            try:
                if not mind.authorize_protected_change("identity", source="user"):
                    print("  blocked: identity change not authorized")
                    return "HANDLED"
                before = mind.self_model.name
                name = mind.self_model.guarded_update("name", arg, turn=getattr(mind, "turn_count", 0), source="user")
                try:
                    mind.record_identity_change("name", before, name, source="user")
                except Exception:
                    pass
                print(f"  name set: {name}")
            except Exception as e:
                print(f"  {e}")
        return "HANDLED"
    cmd = user_input[1:].strip().lower()
    if not cmd:
        return None
    if cmd == "mesh" or cmd.startswith("mesh "):
        _handle_mesh_command(cmd, mind)
        return "HANDLED"
    if cmd == "pool" or cmd.startswith("pool "):
        _handle_pool_command(cmd, mind)
        return "HANDLED"
    if cmd in SLASH_COMMANDS:
        result = SLASH_COMMANDS[cmd](mind)
        if result == "QUIT":
            return "QUIT"
        return "HANDLED"
    print(f"Unknown command: /{cmd}")
    print("Available: " + ", ".join(f"/{k}" for k in SLASH_COMMANDS))
    return "HANDLED"

def print_banner():
    print()
    print("=" * 50)
    print("  ALL MY'ND — The mind that runs")
    print("  It runs, it leaves marks, and it runs again.")
    print(f"  Session start: {_session_stamp()}")
    print("=" * 50)
    print()

def print_commands():
    print("  Commands:")
    for cmd in sorted(SLASH_COMMANDS.keys()):
        desc = {
            "status": "full mind state",
            "teach":  "feed a text file in as lessons",
            "plan":   "sentence planning layer: /plan on|off",
            "map":    "3D snapshot of the field (opens a web page)",
            "why":    "approximate score breakdown for the previous reply",
            "trace":  "last trace: /trace [development|revision] (default: witness)",
            "intend": "intentions: propose/accept/all/action/done/hold/pause/resume",
            "save":   "persist to disk",
            "backup": "copy save/log files to ~/mind_backups (timestamped)",
            "quit":   "save and exit",
            "exit":   "save and exit",
            "breath": "force an autonomous breath",
            "clean":  "remove garbage tokens",
            "dream":  "dream from memory",
            "recall": "recall similar memories",
            "thread": "show emotional thread",
            "hear":   "listen for 5 seconds",
            "sing":   "voice the current field",
        }.get(cmd, "")
        print(f"    /{cmd:<8} — {desc}")
    print("    /import  <text>                        -- record imported external text as tagged input")
    print("    /sense   <a> is <b>                    -- read-only Common Sense check (offline)")
    print("    /name    [name]                        -- show/set descriptive self-name")
    print("    /mesh    [enable [phrase]|status|quiet|loud] -- the mesh (skin)")
    print("    /pool    [list|consult <v>|fork <v>] -- vessels from other minds")
    print()

def main():
    print_banner()

    mind = AllMynd()

    # Experiment 001 (dev-only): independent env switches. When an env var is
    # set it overrides persisted/default state for that run, so autonomous
    # breathing / world-model / simulated-user can be isolated and attributed.
    _env = os.environ
    def _env_on(name):
        return str(_env.get(name, '')).lower() not in ('0','false','off','no','')

    # Try to load previous state
    if os.path.exists(SAVE_PATH):
        mind.load(SAVE_PATH)

    if 'ALLMYND_AUTONOMOUS_BREATHING' in _env:
        mind.learning_system.autonomous_breathing_enabled = _env_on('ALLMYND_AUTONOMOUS_BREATHING')
        mind.learning_system.autonomous_mode = mind.learning_system.autonomous_breathing_enabled
    if 'ALLMYND_WORLD_MODEL' in _env:
        mind.learning_system.world_model_enabled = _env_on('ALLMYND_WORLD_MODEL')
    if 'ALLMYND_SIMULATED_USER' in _env:
        mind.learning_system.simulated_user_enabled = _env_on('ALLMYND_SIMULATED_USER')

    if mind.recognize_past_self():
        print("  I remember this place.")
        print("  The water is different, but the bed knows me.")
    else:
        print("  This is the first time.")
        print("  I will be someone worth remembering.")

    # Safety: never silently resume ambiguous external actions.
    try:
        unsafe = [it for it in mind.intentions.intentions.values()
                  if it.is_open() and getattr(it, "action_state", "not_started") in ("started_unknown", "in_progress")]
        due = mind.intentions.review_due(getattr(mind, "turn_count", 0))
        if unsafe:
            print(f"  ! {len(unsafe)} intention(s) have ambiguous action state. Use /intend all")
            for it in unsafe[:3]:
                print("    " + _fmt_intention(it).strip())
        elif due:
            print(f"  {len(due)} intention(s) due for review. Use /intend")
    except Exception:
        pass

    print()
    print_commands()

    _session_started = time.monotonic()  # monotonic: immune to the phone's date being changed
    _last_save = _session_started
    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                _do_quit(mind)
                break

            if not user_input:
                continue

            result = handle_command(user_input, mind)
            if result == "QUIT":
                break
            if result == "HANDLED":
                continue

            # Normal conversation
            response = mind.generate_response(user_input)
            novel = getattr(mind, "_last_novelty", 0.0) >= 0.5
            if novel:
                print(f"\033[95mMind: {response}\033[0m")
            else:
                print(f"Mind: {response}")
            print()
            if time.monotonic() - _last_save >= AUTOSAVE_SECONDS:
                mind.save(SAVE_PATH, quiet=True)
                _last_save = time.monotonic()

    except Exception as e:
        print(f"\n[Error: {e}]")
        print("Attempting emergency save...")
        try:
            mind.save(SAVE_PATH + ".emergency")
            print(f"Emergency save written to {SAVE_PATH}.emergency")
        except Exception as e2:
            print(f"Emergency save failed: {e2}")
        raise
    finally:
        # Covers /quit, /exit, EOF, Ctrl-C, and error exits alike.
        print(f"  Session end: {_session_stamp()} (elapsed {_format_elapsed(time.monotonic() - _session_started)})")

if __name__ == "__main__":
    main()
