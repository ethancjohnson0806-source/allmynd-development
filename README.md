# ALL MY'ND

A rule-based generative mind that runs locally and is designed for private, offline-first use.

## What it is

ALL MY'ND is a research system for exploring a persistent computational mind. It combines:

- a 128-dimensional ternary semantic field;
- layered memory across short-, medium-, slow-, and deep-timescale state;
- speaker regions and identity separation;
- presence and engagement signals;
- mood, desire, values, and reflective processing;
- a statevector-based quantum body used to perturb and shape the semantic field;
- optional phase-field, ambiguity, entanglement-memory, audio, and GhostMesh subsystems;
- local persistence and terminal/browser interfaces.

The generation process is rule-based. It is not an LLM, does not call a cloud model, and does not require an API key. The semantic field settles first; candidate words are then selected according to the settled state and the mind's current context.

The central design boundary is:

> The math layer does not decide what it wants. The mind layer owns identity, memory, values, desire, and action.

## Current quantum path

The active runtime path is:

```text
allmynd.mind.AllMynd
  -> semantic_engine.quantum.QuantumState
    -> semantic_engine.lqe_core.statevector.StatevectorSim
```

The active AllMyND body is currently 12 qubits, organized into intention, attention, and memory registers. The vendored LQE statevector supplies gate execution; the AllMyND wrapper owns registers, noise profiles, partial measurement, field bias, and projection into the ternary field.

The root `quantum_state.py` is a legacy standalone implementation retained for historical comparison. It is not imported by the current mind runtime.

## Status

This is a research artifact, not a finished agent or production system. It runs and has been tested through source-level smoke checks, but passing those checks does not establish scientific validity, consciousness, general intelligence, or production readiness.

The current development snapshot and its provenance are recorded in `STATE_NOTES.md` and `ALLMYND_CHANGELOG.md`. Experimental behavior is documented as implementation, not as evidence of understanding or subjective experience.

## Quick start

Python 3.10+ and NumPy are required.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python run.py
```

The terminal runner persists state to `allmynd_v1.json`. Runtime state is private and should not be committed.

For the local browser interface:

```bash
python mind_server.py
```

Then open <http://127.0.0.1:8080>.

## Phone runner commands

The terminal runner includes additional commands from the latest phone source sync:

- `/plan on` or `/plan off` enables or disables the experimental sentence-planning candidate.
- `/teach <text-file>` reads a local text file as learning input (up to 400 passages per call); it changes mind state, so use `/save` if you want to keep the result.
- `/map` writes an interactive HTML snapshot under `mind_maps/` and serves it on loopback (`127.0.0.1`) for the local browser. The map can contain learned words and recent-memory positions; treat the generated file as private and do not publish it.
- `/why` prints an approximate per-word score breakdown for the previous reply. It uses the state immediately after that reply, so it is a diagnostic proxy, not a causal explanation of why a word was selected.

The sample below was captured from a fresh, disposable 11-turn run using generic test messages, with the hills terrain mode and pink path enabled; camera spin was paused for the capture. No phone save or conversation log was loaded. Real session maps can contain user-specific words and memory positions, so do not publish them.

![Sample AllMyND field map with hills terrain and pink path lines enabled](docs/assets/allmynd-fieldmap-demo.png)

Generated maps, quantum/focus/fluency sidecars, and landmark migration backups are ignored by Git.

## Experimental conversation signals

The 2026-11-30 phone snapshot adds experimental candidate-ranking and turn-observation modules. `MapFocus` measures pairwise similarity among known content-word vectors and learns small ranking weights. `Fluency` learns word-order transitions and sentence shapes from received messages and `/teach` text. `LearnedSpeech` can propose one extra sentence assembled from a previously heard shape with rule-based inflection. `SelfReport` proposes short status candidates from local thresholds, while `DialogueSense` counts heuristic question-and-answer turns. These mechanisms are rule-based and nondeterministic in combination; their outputs are not evidence of comprehension or subjective experience.

Runtime state for the focus and fluency modules is stored beside the save file in private JSON sidecars. The sidecars and their temporary files are excluded by `.gitignore`.

## Development checks

```bash
python -m compileall -q .
python -m unittest discover -s tests -v
```

The repository also retains historical fix scripts. Review them before running; they are provenance artifacts and are not executed automatically.

## Security and local-runtime boundary

1. Keep `mind_server.py` bound to `127.0.0.1` unless a separately reviewed deployment adds authentication and transport security.
2. Treat `allmynd_v1.json`, logs, vessel data, audio, and exported runtime state as private.
3. Never commit API keys, private saves, personal data, or recordings.
4. Review historical patch scripts before running them against a changed source tree.
5. Keep GhostMesh disabled unless you intentionally want network communication; inspect its security settings before using it beyond a trusted local network.

See [`SECURITY.md`](SECURITY.md) for the security boundary.

## Provenance

`STATE_NOTES.md` records the current user-provided phone source snapshot and the earlier reconstructed snapshot's historical provenance. `MD5SUMS.txt` records checksums for key source files in the current sync.

`semantic_engine/lqe_core/statevector.py` is vendored from the [Legitimate Quantum Engine](https://github.com/ethancjohnson0806-source/Legitimate-Quantum-Engine) project. If that upstream file changes, re-vendor it as a whole after comparing behavior and tests rather than hand-editing drift.

## License

MIT. See [`LICENSE`](LICENSE). Citation metadata for this development snapshot is in [`CITATION.cff`](CITATION.cff).
