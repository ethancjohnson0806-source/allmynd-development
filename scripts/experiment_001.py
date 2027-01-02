"""Experiment 001 (dev-only, read-only wrt real saves).

Runs isolated temp minds with independent switches for autonomous breathing,
world-model self-questioning, and simulated-user self-talk. Measures observable
counts/attribution only. No claims about comprehension/consciousness/goal autonomy.
"""
import json, os, random, shutil, sys, tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from allmynd.mind import AllMynd, AUTONOMY_INTERVAL


def run_case(name, breathing, world, simulated, turns=40, seed=4242):
    td = tempfile.mkdtemp(prefix=f"exp001_{name}_")
    old_cwd = os.getcwd()
    os.chdir(td)
    random.seed(seed); np.random.seed(seed)
    m = AllMynd()
    m.log_path = os.path.join(td, 'log.jsonl')
    ls = m.learning_system
    ls.autonomous_breathing_enabled = breathing
    ls.autonomous_mode = breathing
    ls.world_model_enabled = world
    ls.simulated_user_enabled = simulated
    # Drive: some user turns + explicit breath opportunities.
    prompts = ["hello", "what is here?", "I feel calm", "tell me something", "goodbye"] * 8
    breaths = 0
    for i, p in enumerate(prompts[:turns]):
        m.generate_response(p)
        # give breath a deterministic chance: force counter at interval on some turns
        if breathing and i % 5 == 0:
            ls.silence_counter = AUTONOMY_INTERVAL
            old = random.random
            random.random = lambda: 0.0
            try:
                r = ls.autonomous_breath()
            finally:
                random.random = old
            if r:
                breaths += 1
    m.save(os.path.join(td, 'state.json'), quiet=True)
    entries = [json.loads(l) for l in open(m.log_path)] if os.path.exists(m.log_path) else []
    cont = m.continuity
    sources = {}
    for e in cont.experiences.values():
        sources[e.source] = sources.get(e.source, 0) + 1
    mem_tags = {}
    for e in m.memory_archive.entries:
        for t in e.get('tags', []):
            mem_tags[t] = mem_tags.get(t, 0) + 1
    result = {
        'case': name,
        'breathing': breathing, 'world': world, 'simulated': simulated,
        'turns': turns, 'logged_turns': len(entries), 'autonomous_breaths': breaths,
        'continuity_sources': sources,
        'memory_tags': {k: mem_tags[k] for k in sorted(mem_tags)},
        'vocab': len(m.word_strength),
    }
    os.chdir(old_cwd)
    shutil.rmtree(td, ignore_errors=True)
    return result


def main():
    cases = [
        ('all_off', False, False, False),
        ('breath_only', True, False, False),
        ('world_only', False, True, False),
        ('simulated_only', False, False, True),
        ('all_on', True, True, True),
    ]
    results = [run_case(*c) for c in cases]
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
