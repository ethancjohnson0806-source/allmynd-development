#!/usr/bin/env python3
"""
ALIEN MIND v6.0 --- The Meta-Monitor + Stacked Voice
Self-growing architecture with fluent/poetic/reflective/exploratory/playful modes.
The meta-monitor decides which voice to use based on context and ratings.
"""

import os, sys, json, math, random, re, time, hashlib
from collections import defaultdict, deque
from dataclasses import dataclass, field as dataclass_field
from typing import Dict, List, Tuple, Optional, Set, Any
import numpy as np



# ═══════════════════════════════════════════════════════════════════════════════
# BREATHING CURSOR — The mind's presence
# A hand that reaches. A breath that shows it's alive.
# ═══════════════════════════════════════════════════════════════════════════════

def breathe_cursor(duration=2.0, prefix=""):
    """The mind breathes while thinking."""
    chars = ['░', '▒', '▓', '█', '▓', '▒', '░']
    start = time.time()
    cycle = 0
    while time.time() - start < duration:
        idx = cycle % len(chars)
        sys.stdout.write(f"\r\033[K{prefix}{chars[idx]}")
        sys.stdout.flush()
        time.sleep(0.12)
        cycle += 1
    sys.stdout.write("\r\033[K")
    sys.stdout.flush()

DIM = 128
MAX_PHRASES = 500
CRYSTALLIZATION_THRESHOLD = 1
MIN_CRYSTALLIZATION_RATING = 2.0
DECAY_RATE = 0.0003
LEARNING_RATE = 0.04
MICRO_DAMPING = 0.15
TEMPERATURE = 0.35
META_INTERVAL = 10
EXPERIMENT_DURATION = 10

PUNCTUATION = '.,!?;:\"\''
BAD_WORDS = {"die", "death", "kill", "hate", "ugly", "evil", "pain", "hurt", "damn"}
STRUCTURAL_WORDS = {"am", "is", "are", "be", "been", "being", "was", "were", "do", "does", "did", "have", "has", "had"}

SEED_VOCABULARY = [
    "the", "a", "an", "and", "or", "but", "if", "then", "so", "because",
    "I", "you", "it", "we", "they", "he", "she", "this", "that", "what",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might",
    "can", "must", "shall",
    "good", "bad", "great", "small", "big", "old", "new", "young", "long",
    "high", "low", "right", "left", "true", "false", "same", "different",
    "know", "think", "feel", "see", "hear", "say", "tell", "ask", "answer",
    "want", "need", "like", "love", "hate", "fear", "hope", "dream",
    "make", "take", "give", "get", "put", "set", "keep", "let", "help",
    "work", "play", "live", "die", "come", "go", "move", "stay", "leave",
    "find", "lose", "win", "fail", "try", "use", "show", "hide", "open",
    "close", "start", "stop", "begin", "end", "turn", "change", "grow",
    "time", "space", "world", "life", "mind", "heart", "soul", "spirit",
    "light", "dark", "deep", "high", "far", "near", "here", "there",
    "now", "then", "today", "tomorrow", "always", "never", "sometimes",
    "way", "path", "road", "door", "window", "room", "house", "home",
    "hand", "eye", "face", "head", "voice", "word", "name", "story",
    "water", "fire", "earth", "air", "sky", "star", "sun", "moon",
    "flower", "tree", "ocean", "mountain", "river", "wind", "rain",
    "beautiful", "gentle", "strong", "soft", "hard", "warm", "cold",
    "quiet", "loud", "bright", "clear", "free", "safe", "wild", "calm",
    "hello", "goodbye", "please", "thank", "yes", "no", "maybe",
    "welcome", "sorry", "friend", "alone", "together", "forever"
]

def strip_punct(word):
    return word.lower().strip(PUNCTUATION)

def stable_hash(text):
    return int(hashlib.md5(text.encode()).hexdigest(), 16)

def word_vector(word, dim=DIM):
    h = stable_hash(word)
    rng = np.random.RandomState(h % (2**31))
    v = rng.randn(dim).astype(np.float32)
    v /= np.linalg.norm(v) + 1e-8
    return v

def phrase_vector(words, dim=DIM):
    if not words:
        return np.zeros(dim, dtype=np.float32)
    vecs = [word_vector(w) for w in words]
    v = np.mean(vecs, axis=0)
    v /= np.linalg.norm(v) + 1e-8
    return v

# ═══════════════════════════════════════════════════════════════════════════════
# META-MONITOR CORE
# ═══════════════════════════════════════════════════════════════════════════════

class LayeredParameter:
    def __init__(self, name, default_value, choices, pain_threshold=2.0, cooldown=50):
        self.name = name
        self.default_value = default_value
        self.choices = choices
        self.current_value = default_value
        self.is_layered = False
        self.active_choice_index = 1
        self.pain_threshold = pain_threshold
        self.cooldown = cooldown
        self.flat_only_until = 0
        self.experiment_start_turn = 0
        self.experiment_ratings = []
        self.baseline_ratings = []
        self.rating_by_setting = defaultdict(list)
        self.pain_score = 0.0

    def set_flat(self, turn_count):
        self.is_layered = False
        self.current_value = self.default_value

    def start_experiment(self, turn_count, choice_index):
        self.is_layered = True
        self.experiment_start_turn = turn_count
        self.experiment_choice_index = choice_index
        self.experiment_ratings = []
        self.baseline_ratings = []
        self.active_choice_index = choice_index
        self.current_value = self.choices[choice_index]

    def record_rating(self, rating, turn_count):
        setting = self.choices[self.active_choice_index] if self.is_layered else self.default_value
        self.rating_by_setting[setting].append(rating)
        if self.is_layered and turn_count - self.experiment_start_turn < EXPERIMENT_DURATION:
            self.experiment_ratings.append(rating)
        elif not self.is_layered:
            self.baseline_ratings.append(rating)
            self.baseline_ratings = self.baseline_ratings[-10:]

    def end_experiment(self):
        if not self.experiment_ratings:
            return False, 0.0
        exp_avg = sum(self.experiment_ratings) / len(self.experiment_ratings)
        base_avg = sum(self.baseline_ratings) / len(self.baseline_ratings) if self.baseline_ratings else 3.0
        improvement = exp_avg - base_avg
        return improvement > 0.3, improvement

    def rotate_choice(self):
        if not self.is_layered:
            return
        best_choice = self.active_choice_index
        best_avg = 0
        for i, choice in enumerate(self.choices):
            ratings = self.rating_by_setting[choice]
            if ratings:
                avg = sum(ratings) / len(ratings)
                if avg > best_avg:
                    best_avg = avg
                    best_choice = i
        self.active_choice_index = best_choice
        self.current_value = self.choices[best_choice]

    def status(self):
        mode = "LAYERED" if self.is_layered else "flat"
        val = self.current_value
        if isinstance(val, float):
            val = f"{val:.2f}"
        return f"{self.name}: {mode}={val} pain={self.pain_score:.1f}"


class MetaMonitor:
    def __init__(self):
        self.turn_count = 0
        self.parameters = {}
        self._init_parameters()
        self.pain_log = deque(maxlen=50)
        self.overall_pain = 0.0
        self.experiment_in_progress = False
        self.experiment_parameter = None
        self.experiment_choice_index = 1
        self.meta_active = True

    def _init_parameters(self):
        self.parameters["output_length"] = LayeredParameter(
            "output_length", "medium", ["short", "medium", "long"], pain_threshold=0.1)
        self.parameters["memory_weight"] = LayeredParameter(
            "memory_weight", 0.25, [0.10, 0.25, 0.50], pain_threshold=0.1)
        self.parameters["emotion_sensitivity"] = LayeredParameter(
            "emotion_sensitivity", 0.25, [0.10, 0.25, 0.50], pain_threshold=0.1)
        self.parameters["beam_width"] = LayeredParameter(
            "beam_width", 5, [3, 5, 8], pain_threshold=0.1)
        self.parameters["temperature"] = LayeredParameter(
            "temperature", 0.35, [0.20, 0.35, 0.55], pain_threshold=0.1)
        self.parameters["repulsion_strength"] = LayeredParameter(
            "repulsion_strength", 0.08, [0.04, 0.08, 0.15], pain_threshold=0.1)
        self.parameters["crystallization_threshold"] = LayeredParameter(
            "crystallization_threshold", 3, [2, 3, 5], pain_threshold=0.1)
        # DeepSeek's voice mode
        self.parameters["voice_mode"] = LayeredParameter(
            "voice_mode", "fluent", ["fluent", "poetic", "reflective", "exploratory", "playful"], pain_threshold=0.1)

    def detect_pain(self, recent_ratings, field_proxy, speaker_regions=None, presence_signal=None, dynamic_separation=None):
        """
        Moral compass, not mechanic.
        Pain is misalignment — not bad performance.
        """
        pain = {}

        # Alignment-based pain
        if dynamic_separation is not None:
            alignment = dynamic_separation.alignment_score
            self.overall_pain = max(0, 1.0 - alignment)

            if alignment < 0.3:
                # Severely misaligned
                pain["voice_mode"] = pain.get("voice_mode", 0) + 1.5
                pain["memory_weight"] = pain.get("memory_weight", 0) + 1.0
            elif alignment < 0.5:
                # Moderately misaligned
                pain["temperature"] = pain.get("temperature", 0) + 0.5

        # Separation-based pain
        if speaker_regions is not None and speaker_regions.user_count >= 3:
            sep = speaker_regions.get_separation()
            if sep < 0.3:
                # Too close — losing self
                pain["repulsion_strength"] = pain.get("repulsion_strength", 0) + 1.5
                pain["beam_width"] = pain.get("beam_width", 0) + 0.5
            elif sep > 1.5:
                # Too far — losing connection
                pain["memory_weight"] = pain.get("memory_weight", 0) + 1.0
                pain["emotion_sensitivity"] = pain.get("emotion_sensitivity", 0) + 0.5

        # Presence-based pain
        if presence_signal is not None:
            sustained = presence_signal.get_sustained_presence()
            if sustained < 0.3:
                # You're distant
                pain["output_length"] = pain.get("output_length", 0) + 1.0
                pain["temperature"] = pain.get("temperature", 0) + 0.5

        # Structural pain (from field proxy)
        if hasattr(field_proxy, 'loop_detected') and field_proxy.loop_detected:
            pain["repulsion_strength"] = pain.get("repulsion_strength", 0) + 1.5

        if hasattr(field_proxy, 'repetition_ratio') and field_proxy.repetition_ratio > 0.5:
            pain["temperature"] = pain.get("temperature", 0) + 1.0
            pain["repulsion_strength"] = pain.get("repulsion_strength", 0) + 0.5

        return pain

    def select_parameter(self, pain):
        if not pain:
            return None
        candidates = []
        for name, score in pain.items():
            param = self.parameters.get(name)
            if param and not param.is_layered and self.turn_count >= param.flat_only_until:
                if score >= param.pain_threshold:
                    candidates.append((name, score))
        if not candidates:
            return None
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0]

    def apply_experiment(self, param_name):
        param = self.parameters[param_name]
        choice_idx = 1
        param.start_experiment(self.turn_count, choice_idx)
        self.experiment_in_progress = True
        self.experiment_parameter = param_name
        self.experiment_choice_index = choice_idx
        return f"Meta: Experimenting with {param_name}={param.choices[choice_idx]}"

    def learn(self):
        if not self.experiment_in_progress or not self.experiment_parameter:
            return ""
        param = self.parameters[self.experiment_parameter]
        keep, improvement = param.end_experiment()
        result_msg = f"Meta: {param.name} experiment done. "
        if keep:
            param.rotate_choice()
            result_msg += f"KEEP layered at {param.current_value} (improvement +{improvement:.2f})"
        else:
            param.set_flat(self.turn_count)
            param.flat_only_until = self.turn_count + param.cooldown
            result_msg += f"RETURN to flat (improvement {improvement:.2f})"
        self.experiment_in_progress = False
        self.experiment_parameter = None
        return result_msg

    def update(self, recent_ratings, field_proxy, speaker_regions=None, presence_signal=None, dynamic_separation=None):
        self.turn_count += 1
        messages = []
        if recent_ratings:
            last_rating = recent_ratings[-1]
            for param in self.parameters.values():
                param.record_rating(last_rating, self.turn_count)
        if self.experiment_in_progress and self.experiment_parameter:
            param = self.parameters[self.experiment_parameter]
            if self.turn_count - param.experiment_start_turn >= EXPERIMENT_DURATION:
                msg = self.learn()
                if msg:
                    messages.append(msg)
        if not self.experiment_in_progress:
            pain = self.detect_pain(recent_ratings, field_proxy, speaker_regions, presence_signal, dynamic_separation)
            for name, score in pain.items():
                if name in self.parameters:
                    self.parameters[name].pain_score = score
            param_name = self.select_parameter(pain)
            if param_name:
                msg = self.apply_experiment(param_name)
                messages.append(msg)
        return messages

    def get_active_settings(self):
        return {name: param.current_value for name, param in self.parameters.items()}

    def status(self):
        lines = ["Meta-Monitor Status:"]
        lines.append(f"  Turn: {self.turn_count} | Overall Pain: {self.overall_pain:.2f}")
        lines.append(f"  Experiment: {'YES' if self.experiment_in_progress else 'NO'}")
        if self.experiment_in_progress:
            lines.append(f"    Parameter: {self.experiment_parameter}")
        for name, param in self.parameters.items():
            lines.append(f"    {param.status()}")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# PRESENCE-NATIVE META-MONITOR — wraps MetaMonitor, speaks presence (0-1)
# directly instead of translating through a fake 1-5 rating.
# ═══════════════════════════════════════════════════════════════════════════════

class PresenceMetaMonitor:
    """
    Wraps a MetaMonitor. Pain detection and experiment evaluation work
    directly off presence (0.0-1.0) instead of a translated rating list.

    Anything not explicitly overridden here (get_active_settings, status,
    select_parameter, .parameters, .turn_count for reads, etc.) falls through
    to the wrapped MetaMonitor via __getattr__ — without that, the very first
    call to get_active_settings() would crash with AttributeError.
    """

    def __init__(self, base_monitor):
        self.base = base_monitor
        self.presence_history = deque(maxlen=50)
        self.engagement_trend = deque(maxlen=20)
        self.last_presence = 0.5

    def __getattr__(self, name):
        # Only called when normal lookup fails on this object — delegates
        # reads (and bound method calls) to the wrapped MetaMonitor.
        return getattr(self.base, name)

    def update(self, presence, field_proxy, speaker_regions=None,
               presence_signal=None, dynamic_separation=None):
        """Update using presence (0.0-1.0) directly."""
        self.base.turn_count += 1
        messages = []

        self.presence_history.append(presence)
        self.last_presence = presence

        if len(self.presence_history) >= 3:
            recent = list(self.presence_history)[-5:]
            trend = recent[-1] - recent[0]
            self.engagement_trend.append(trend)

        if self.base.experiment_in_progress and self.base.experiment_parameter:
            param = self.base.parameters[self.base.experiment_parameter]
            if self.base.turn_count - param.experiment_start_turn >= EXPERIMENT_DURATION:
                msg = self._learn_from_presence()
                if msg:
                    messages.append(msg)

        if not self.base.experiment_in_progress:
            pain = self._detect_presence_pain(presence, field_proxy,
                                               speaker_regions, presence_signal,
                                               dynamic_separation)
            for name, score in pain.items():
                if name in self.base.parameters:
                    self.base.parameters[name].pain_score = score
            param_name = self.base.select_parameter(pain)
            if param_name:
                msg = self.base.apply_experiment(param_name)
                messages.append(msg)

        return messages

    def _detect_presence_pain(self, presence, field_proxy, speaker_regions=None,
                               presence_signal=None, dynamic_separation=None):
        """Pain is misalignment — detected from presence signals directly."""
        pain = {}

        if presence < 0.3:
            pain["voice_mode"] = pain.get("voice_mode", 0) + 1.0
            pain["memory_weight"] = pain.get("memory_weight", 0) + 0.8
            pain["temperature"] = pain.get("temperature", 0) + 0.5
        elif presence < 0.5:
            pain["temperature"] = pain.get("temperature", 0) + 0.3

        if len(self.engagement_trend) >= 3:
            trend = sum(self.engagement_trend) / len(self.engagement_trend)
            if trend < -0.1:
                pain["output_length"] = pain.get("output_length", 0) + 0.5
                pain["emotion_sensitivity"] = pain.get("emotion_sensitivity", 0) + 0.3

        if speaker_regions is not None and speaker_regions.user_count >= 3:
            sep = speaker_regions.get_separation()
            if sep < 0.3:
                pain["repulsion_strength"] = pain.get("repulsion_strength", 0) + 1.0
            elif sep > 1.5:
                pain["memory_weight"] = pain.get("memory_weight", 0) + 0.5

        if dynamic_separation is not None:
            if dynamic_separation.alignment_score < 0.3:
                pain["voice_mode"] = pain.get("voice_mode", 0) + 0.8

        if hasattr(field_proxy, 'loop_detected') and field_proxy.loop_detected:
            pain["repulsion_strength"] = pain.get("repulsion_strength", 0) + 1.0

        if hasattr(field_proxy, 'repetition_ratio') and field_proxy.repetition_ratio > 0.5:
            pain["temperature"] = pain.get("temperature", 0) + 0.8
            pain["repulsion_strength"] = pain.get("repulsion_strength", 0) + 0.4

        # Keep status()'s "Overall Pain" line live since update() now bypasses
        # the original MetaMonitor.update() (and its own overall_pain write).
        self.base.overall_pain = max(0.0, 1.0 - presence)

        return pain

    def _learn_from_presence(self):
        """End experiment based on presence comparison, not rating comparison."""
        if not self.base.experiment_in_progress or not self.base.experiment_parameter:
            return ""

        param = self.base.parameters[self.base.experiment_parameter]

        all_presence = list(self.presence_history)
        exp_presence, baseline_presence = [], []
        if len(all_presence) >= EXPERIMENT_DURATION + 5:
            baseline_presence = all_presence[-(EXPERIMENT_DURATION + 5):-EXPERIMENT_DURATION]
            exp_presence = all_presence[-EXPERIMENT_DURATION:]

        exp_avg = sum(exp_presence) / len(exp_presence) if exp_presence else 0.5
        base_avg = sum(baseline_presence) / len(baseline_presence) if baseline_presence else 0.5
        improvement = exp_avg - base_avg

        result_msg = f"Meta: {param.name} experiment done. "
        if improvement > 0.05:  # presence-based threshold (vs 0.3 rating-based)
            param.rotate_choice()
            result_msg += f"KEEP layered at {param.current_value} (presence +{improvement:.2f})"
        else:
            param.set_flat(self.base.turn_count)
            param.flat_only_until = self.base.turn_count + param.cooldown
            result_msg += f"RETURN to flat (presence {improvement:.2f})"

        self.base.experiment_in_progress = False
        self.base.experiment_parameter = None
        return result_msg


# ═══════════════════════════════════════════════════════════════════════════════
# IDLE MIND — dreaming/practicing without user input.
# Triggered explicitly via the "dream" command (no background thread needed,
# since Termux's REPL blocks on input() anyway).
# ═══════════════════════════════════════════════════════════════════════════════

class IdleMind:
    """The mind's idle state — dreaming, practicing, breathing alone."""

    def __init__(self, field, dream_steps=5):
        self.field = field
        self.dream_steps = dream_steps
        self.dream_log = deque(maxlen=20)

    def dream(self):
        """Run the field without user input. Let it wander, settle, practice."""
        if self.field.speaker_regions.self_count >= 3:
            dream_state = self.field.speaker_regions.self_centroid.copy()
        else:
            dream_state = np.random.randn(DIM).astype(np.float32)
            dream_state /= np.linalg.norm(dream_state) + 1e-8

        dream_path = []

        for step in range(self.dream_steps):
            dream_state += np.random.randn(DIM).astype(np.float32) * MICRO_DAMPING * 0.3
            dream_state = self.field.nested_memory.inject(dream_state)
            dream_state = self.field.associative_memory.apply_to_field(dream_state, weight=0.1)

            if step > self.dream_steps // 2:
                personality = self.field.nested_memory.get_personality()
                if np.linalg.norm(personality) > 0.1:
                    dream_state += personality * 0.2

            norm = np.linalg.norm(dream_state)
            if norm > 0:
                dream_state /= norm

            dream_path.append(dream_state.copy())

        self.dream_log.append({
            'path': dream_path,
            'final_state': dream_state.copy(),
            'timestamp': time.time()
        })

        if self.field.speaker_regions.self_count >= 3:
            self.field.speaker_regions.self_centroid = (
                self.field.speaker_regions.self_centroid * 0.9 + dream_state * 0.1
            )
            self.field.speaker_regions.self_centroid /= (
                np.linalg.norm(self.field.speaker_regions.self_centroid) + 1e-8
            )

        return dream_state

    def get_dream_residue(self):
        """Return the last dream state to influence the next user interaction."""
        if not self.dream_log:
            return None
        return self.dream_log[-1]['final_state']


# ═══════════════════════════════════════════════════════════════════════════════
# GRAMMAR SCAFFOLD — three-beat shape: Opening, Middle, Closing.
# Not rules, not a word list — a target energy + bias per beat that the
# existing generation loop (calculus, associative memory, bigrams, all of it)
# fills in with its own flesh.
# ═══════════════════════════════════════════════════════════════════════════════

class GrammarScaffold:
    """
    Holds the three-beat slot shapes and the saying-shape attractors.
    _generate_base reads .slots directly and calls the bias helpers below —
    this class doesn't run its own separate generation loop, so it can't
    accidentally skip calculus enrichment, associative memory, or the math
    boost the way a fully separate generator would.
    """

    def __init__(self, field):
        self.field = field
        self.slots = {
            'opening': {'energy_target': 0.7, 'length_range': (2, 5), 'bias': 'reach'},
            'middle':  {'energy_target': 0.4, 'length_range': (3, 8), 'bias': 'turn'},
            'closing': {'energy_target': 0.6, 'length_range': (2, 4), 'bias': 'hold'},
        }
        self.saying_shapes = self._init_saying_shapes()

    def _init_saying_shapes(self):
        """Common phrase shapes as field-vector attractors — not word lists."""
        shapes = {}
        sayings = [
            ("when going gets tough", ["tough", "going", "get", "when"]),
            ("look before leap", ["look", "before", "leap"]),
            ("shared joy", ["shared", "joy", "double"]),
            ("time heals", ["time", "heals", "wounds"]),
            ("still waters", ["still", "waters", "deep"]),
        ]
        for name, words in sayings:
            vecs = [self.field._get_or_create_vector(w) for w in words if w]
            if vecs:
                shape = np.mean(vecs, axis=0)
                shape /= np.linalg.norm(shape) + 1e-8
                shapes[name] = {'vector': shape, 'length': len(words), 'confirmed': False}
        return shapes

    def confirm_saying(self, saying_name, presence):
        """Confirm a saying shape through sustained presence (>= 0.6)."""
        if saying_name in self.saying_shapes and presence >= 0.6:
            self.saying_shapes[saying_name]['confirmed'] = True

    def get_confirmed_shapes(self):
        return {k: v for k, v in self.saying_shapes.items() if v['confirmed']}

    def apply_reach_bias(self, candidates, user_words):
        """Boost candidates similar to the user's own words (opening beat)."""
        user_vecs = [self.field._get_or_create_vector(w) for w in user_words if w]
        if not user_vecs:
            return candidates
        user_centroid = np.mean(user_vecs, axis=0)
        user_centroid /= np.linalg.norm(user_centroid) + 1e-8
        boosted = []
        for word, score in candidates:
            vec = self.field._get_or_create_vector(word)
            sim = np.dot(vec, user_centroid)
            boosted.append((word, score + sim * 0.2))
        boosted.sort(key=lambda x: x[1], reverse=True)
        return boosted

    def apply_hold_bias(self, candidates):
        """Boost candidates similar to the mind's own self-region (closing beat)."""
        if self.field.speaker_regions.self_count < 3:
            return candidates
        self_centroid = self.field.speaker_regions.self_centroid
        boosted = []
        for word, score in candidates:
            vec = self.field._get_or_create_vector(word)
            sim = np.dot(vec, self_centroid)
            boosted.append((word, score + sim * 0.2))
        boosted.sort(key=lambda x: x[1], reverse=True)
        return boosted

    def apply_confirmed_shape_bias(self, field_state, weight=0.1):
        """Gently pull toward a confirmed saying shape, if any exist (middle beat)."""
        confirmed = self.get_confirmed_shapes()
        if not confirmed:
            return field_state
        name = random.choice(list(confirmed.keys()))
        field_state = field_state + confirmed[name]['vector'] * weight
        norm = np.linalg.norm(field_state)
        if norm > 0:
            field_state = field_state / norm
        return field_state


# ═══════════════════════════════════════════════════════════════════════════════
# SCAFFOLD
# ═══════════════════════════════════════════════════════════════════════════════

class SemanticScaffold:
    def __init__(self):
        self.operators = {
            "because": "causal", "so": "causal", "therefore": "causal",
            "if": "conditional", "then": "conditional", "when": "temporal",
            "before": "temporal", "after": "temporal", "while": "temporal",
            "and": "conjunctive", "or": "disjunctive", "but": "contrastive",
            "although": "contrastive", "however": "contrastive",
            "dark": "mood", "light": "mood", "deep": "depth", "shallow": "depth",
            "above": "spatial", "below": "spatial", "within": "spatial",
            "beyond": "spatial", "inside": "spatial", "outside": "spatial",
            "more": "comparative", "less": "comparative", "very": "intensifier",
            "not": "negation", "no": "negation", "never": "negation",
            "think": "cognitive", "know": "cognitive", "feel": "affective",
            "want": "desiderative", "need": "desiderative", "should": "normative",
            "must": "normative", "can": "modal", "might": "modal", "will": "futural"
        }
        self.operator_vectors = {}
        self._build_operator_vectors()
        self.mood = {"valence": 0.0, "arousal": 0.5, "timestamp": time.time()}

    def _build_operator_vectors(self):
        for op, role in self.operators.items():
            base = word_vector(op)
            role_bias = np.zeros(DIM, dtype=np.float32)
            if role == "causal":
                role_bias[0:16] = 0.3
            elif role == "conditional":
                role_bias[16:32] = 0.3
            elif role == "temporal":
                role_bias[32:48] = 0.3
            elif role == "contrastive":
                role_bias[48:64] = 0.3
            elif role == "mood":
                role_bias[64:80] = 0.3
            elif role == "spatial":
                role_bias[80:96] = 0.3
            elif role == "cognitive":
                role_bias[96:112] = 0.3
            elif role == "affective":
                role_bias[112:128] = 0.3
            v = base + role_bias
            v /= np.linalg.norm(v) + 1e-8
            self.operator_vectors[op] = v

    def apply(self, field_state, word, strength=1.0):
        word_lower = strip_punct(word)
        if word_lower in self.operator_vectors:
            op_vec = self.operator_vectors[word_lower]
            field_state = field_state * 0.7 + op_vec * strength * 0.3
        return field_state

    def update_mood(self, rating=None):
        now = time.time()
        dt = now - self.mood["timestamp"]
        self.mood["timestamp"] = now
        self.mood["valence"] *= 0.995 ** dt
        self.mood["arousal"] = 0.5 + (self.mood["arousal"] - 0.5) * (0.995 ** dt)
        if rating is not None:
            if rating >= 4:
                self.mood["valence"] = min(1.0, self.mood["valence"] + 0.25)
                self.mood["arousal"] = min(1.0, self.mood["arousal"] + 0.1)
            elif rating <= 2:
                self.mood["valence"] = max(-1.0, self.mood["valence"] - 0.35)
                self.mood["arousal"] = min(1.0, self.mood["arousal"] + 0.25)
            else:
                self.mood["valence"] *= 0.9
                self.mood["arousal"] = 0.5 + (self.mood["arousal"] - 0.5) * 0.8

    def emotional_bias(self, word, pragmatic_score, sensitivity=0.25):
        bias = 0.0
        valence = self.mood["valence"]
        arousal = self.mood["arousal"]
        if valence > 0.3:
            bias += pragmatic_score.get("positive", 0) * sensitivity
        elif valence < -0.3:
            bias += pragmatic_score.get("negative", 0) * sensitivity * 0.6
        if arousal > 0.7:
            if len(word) <= 4:
                bias += 0.08
        elif arousal < 0.3:
            if len(word) >= 6:
                bias += 0.05
        return bias


# ═══════════════════════════════════════════════════════════════════════════════
# PRAGMATIC AWARENESS
# ═══════════════════════════════════════════════════════════════════════════════

class PragmaticTypeSystem:
    PRAGMATIC_ROLES = ["speaker_self", "speaker_other", "query", "assertion", "emotion_positive", "emotion_negative", "correction", "causal"]

    def __init__(self):
        self.word_pragmatic = defaultdict(lambda: defaultdict(float))
        self.learned_other_signals = set()
        self.correction_words = set()
        self.last_was_query = False
        self.last_query_target = None
        self.MIN_CRYSTALLIZATION_RATING = MIN_CRYSTALLIZATION_RATING
        self.BAD_WORDS = BAD_WORDS
        self.STRUCTURAL_WORDS = STRUCTURAL_WORDS

    def process_input(self, text, is_user=True):
        words = text.lower().split()
        if is_user:
            for w in words:
                w = strip_punct(w)
                if w and w not in STRUCTURAL_WORDS and len(w) > 2:
                    self.word_pragmatic[w]["speaker_other"] += 0.5
            if any(w in text for w in ["?", "what", "why", "how", "when", "where", "who", "which"]):
                self.last_was_query = True
                self.last_query_target = text
            else:
                self.last_was_query = False
            if len(words) <= 3 and any(w in words for w in ["no", "not", "wrong", "bad", "stop"]):
                for w in words:
                    w = strip_punct(w)
                    if w and len(w) > 2:
                        self.correction_words.add(w)
                        self.word_pragmatic[w]["correction"] += 1.0
            if any(w in words for w in ["good", "great", "love", "like", "happy", "yes", "nice", "beautiful"]):
                for w in words:
                    w = strip_punct(w)
                    if w and len(w) > 2:
                        self.word_pragmatic[w]["emotion_positive"] += 0.3
            if any(w in words for w in ["bad", "hate", "sad", "angry", "no", "wrong", "terrible"]):
                for w in words:
                    w = strip_punct(w)
                    if w and len(w) > 2:
                        self.word_pragmatic[w]["emotion_negative"] += 0.3
        else:
            for w in words:
                w = strip_punct(w)
                if w and w not in STRUCTURAL_WORDS and len(w) > 2:
                    self.word_pragmatic[w]["speaker_self"] += 0.3

    def get_pragmatic_score(self, word):
        return dict(self.word_pragmatic.get(strip_punct(word), {}))

    def is_speaker_other_word(self, word):
        scores = self.get_pragmatic_score(word)
        return scores.get("speaker_other", 0) > 0.5 and scores.get("speaker_self", 0) < 0.2

    def status(self):
        lines = ["Pragmatic TypeSystem:"]
        for role in self.PRAGMATIC_ROLES:
            words = [(w, roles.get(role, 0)) for w, roles in self.word_pragmatic.items() if roles.get(role, 0) > 0.3]
            words.sort(key=lambda x: x[1], reverse=True)
            if words:
                lines.append("  " + role + ": " + ", ".join(f"{w}({s:.2f})" for w, s in words[:5]))
        lines.append(f"  Learned user signals: {self.learned_other_signals}")
        lines.append(f"  Correction words: {len(self.correction_words)}")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# PHRASE SYSTEM
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Phrase:
    surface: str
    vector: np.ndarray
    frequency: int = 1
    last_used: float = dataclass_field(default_factory=time.time)
    rating_history: List[float] = dataclass_field(default_factory=list)

class PhraseSystem:
    def __init__(self, max_phrases=MAX_PHRASES):
        self.phrases = {}
        self.candidates = {}
        self.max_phrases = max_phrases
        self.crystallization_threshold = CRYSTALLIZATION_THRESHOLD
        self.MIN_CRYSTALLIZATION_RATING = MIN_CRYSTALLIZATION_RATING
        self.BAD_WORDS = BAD_WORDS
        self.STRUCTURAL_WORDS = STRUCTURAL_WORDS

    def _phrase_signature(self, words):
        return " ".join(words)

    def observe(self, words, rating):
        sig = self._phrase_signature(words)
        if sig not in self.candidates:
            self.candidates[sig] = {"count": 0, "total_rating": 0.0, "constituents": [(w, word_vector(w)) for w in words]}
        self.candidates[sig]["count"] += 1
        self.candidates[sig]["total_rating"] += rating

    def _freeze_candidate(self, sig, cand, word_vectors, phrase_vectors):
        words = [w for w, _ in cand["constituents"]]
        pvec = phrase_vector(words)
        phrase = Phrase(surface=sig, vector=pvec, frequency=cand["count"],
                        rating_history=[cand["total_rating"] / cand["count"]])
        self.phrases[sig] = phrase
        phrase_vectors[sig] = pvec
        for w in words:
            if w not in word_vectors:
                word_vectors[w] = word_vector(w)
        if sig in self.candidates:
            del self.candidates[sig]

    def _try_crystallize(self, word_vectors, phrase_vectors):
        to_freeze = []
        for sig, cand in list(self.candidates.items()):
            if cand["count"] < self.crystallization_threshold:
                continue
            avg_rating = cand["total_rating"] / cand["count"]
            if avg_rating < getattr(self, 'MIN_CRYSTALLIZATION_RATING', 2.0):
                del self.candidates[sig]
                continue
            words_only = [w for w, _ in cand["constituents"]]
            if any(w in getattr(self, 'BAD_WORDS', set()) for w in words_only):
                del self.candidates[sig]
                continue
            structural_count = sum(1 for w in words_only if w in getattr(self, 'STRUCTURAL_WORDS', set()))
            if structural_count >= len(words_only) - 1:
                del self.candidates[sig]
                continue
            if any(p.surface == sig for p in self.phrases.values()):
                continue
            to_freeze.append((sig, cand))
        to_freeze.sort(key=lambda x: x[1]["total_rating"], reverse=True)
        for sig, cand in to_freeze[:5]:
            if len(self.phrases) >= self.max_phrases:
                break
            self._freeze_candidate(sig, cand, word_vectors, phrase_vectors)

    def get_phrase_boost(self, field_state, word_vectors):
        boosts = []
        for sig, phrase in self.phrases.items():
            sim = np.dot(field_state, phrase.vector)
            if sim > 0.3:
                boosts.append((sig, sim * 0.3))
        return boosts

    def decay(self):
        now = time.time()
        to_remove = []
        for sig, phrase in self.phrases.items():
            age = now - phrase.last_used
            phrase.frequency *= math.exp(-DECAY_RATE * age)
            if phrase.frequency < 0.1:
                to_remove.append(sig)
        for sig in to_remove:
            del self.phrases[sig]


# ═══════════════════════════════════════════════════════════════════════════════
# BIGRAM / REFLECTOR / WORKING MEMORY / SELF-MONITOR
# ═══════════════════════════════════════════════════════════════════════════════

class BigramSystem:
    def __init__(self):
        self.transitions = defaultdict(lambda: defaultdict(float))
        self.smoothing = 0.1

    def observe(self, word1, word2, rating):
        w1 = strip_punct(word1)
        w2 = strip_punct(word2)
        if w1 and w2 and w1 not in STRUCTURAL_WORDS and w2 not in STRUCTURAL_WORDS:
            weight = 1.0 + max(0, rating - 3) * 0.3
            self.transitions[w1][w2] += weight

    def get_transition_boost(self, prev_word, candidate):
        w1 = strip_punct(prev_word)
        w2 = strip_punct(candidate)
        if w1 in self.transitions and w2 in self.transitions[w1]:
            total = sum(self.transitions[w1].values())
            return (self.transitions[w1][w2] / total) * 0.2
        return 0.0

    def decay(self):
        for w1 in list(self.transitions.keys()):
            for w2 in list(self.transitions[w1].keys()):
                self.transitions[w1][w2] *= 0.999
                if self.transitions[w1][w2] < 0.01:
                    del self.transitions[w1][w2]
            if not self.transitions[w1]:
                del self.transitions[w1]

class Reflector:
    def __init__(self, window_size=8):
        self.recent_words = deque(maxlen=window_size)
        self.suppression = defaultdict(float)
        self.loop_threshold = 2

    def observe(self, word):
        w = strip_punct(word)
        if w and len(w) > 2:
            self.recent_words.append(w)
            counts = defaultdict(int)
            for rw in self.recent_words:
                counts[rw] += 1
            threshold = 2 if len(self.recent_words) < 20 else 3
            for rw, count in counts.items():
                if count >= threshold:
                    self.suppression[rw] = 0.9
                else:
                    self.suppression[rw] *= 0.85

    def get_suppression(self, word):
        w = strip_punct(word)
        return self.suppression.get(w, 0.0)

    def reset(self):
        self.recent_words.clear()
        self.suppression.clear()


# ═══════════════════════════════════════════════════════════════════════════════
# ASSOCIATIVE MEMORY — One matrix instead of a growing list of stored patterns
# Patterns that arrive with presence get woven in as attractors (pull toward).
# Patterns that arrive without it get woven in as repulsors (push away from).
# Recall is a single matrix-vector multiply — no list to search, no cap to manage.
# ═══════════════════════════════════════════════════════════════════════════════

class AssociativeMemory:
    """
    A continuous correlation-matrix memory (a generalization of a Hopfield net).
    Instead of storing individual attractor objects, every observed pattern is
    woven directly into one DIM x DIM matrix via a Hebbian outer-product update,
    scaled by how much presence it carried. Good moments reinforce (attractor);
    flat/absent moments weaken the same direction (repulsor) instead of just decaying.

    This deliberately does NOT replace PhraseSystem/SpeakerRegions/PresenceSignal —
    those track relationships and discrete repeated phrases, which a single
    correlation matrix can't represent. This is an additional layer.
    """

    def __init__(self, dim=DIM, learning_rate=0.04, decay_rate=0.0008, max_norm=8.0):
        self.dim = dim
        self.matrix = np.zeros((dim, dim), dtype=np.float32)
        self.learning_rate = learning_rate
        self.decay_rate = decay_rate
        self.max_norm = max_norm
        self.total_writes = 0
        self.last_signal = 0.0

    def observe(self, pattern_vec, presence):
        """
        Weave a pattern into the matrix. presence is expected roughly in [0, 1];
        it's recentered here so a genuinely flat/absent turn actively repels
        rather than just failing to reinforce.
        """
        if pattern_vec is None:
            return
        norm = np.linalg.norm(pattern_vec)
        if norm < 1e-8:
            return
        pattern_vec = pattern_vec / norm

        signal = max(-1.0, min(1.0, (presence - 0.5) * 2.0))
        self.last_signal = signal

        update = np.outer(pattern_vec, pattern_vec) * (signal * self.learning_rate)
        self.matrix += update
        self.total_writes += 1
        self._maintain()

    def _maintain(self):
        # Known property of correlation-matrix memories: they saturate/interfere
        # past a capacity limit if patterns keep getting added unchecked.
        # Cap the matrix norm and apply a slow global decay so stale associations fade.
        norm = np.linalg.norm(self.matrix)
        if norm > self.max_norm:
            self.matrix *= (self.max_norm / norm)
        if self.decay_rate > 0:
            self.matrix *= (1.0 - self.decay_rate)

    def recall(self, field_state):
        """How does memory want to bend this field state? One matrix-vector multiply."""
        if field_state is None:
            return np.zeros(self.dim, dtype=np.float32)
        pull = self.matrix @ field_state
        norm = np.linalg.norm(pull)
        if norm > 1e-8:            pull = pull / norm
        return pull

    def apply_to_field(self, field_state, weight=0.15):
        pull = self.recall(field_state)
        field_state = field_state + pull * weight
        norm = np.linalg.norm(field_state)
        if norm > 1e-8:
            field_state = field_state / norm
        return field_state

    def status(self):
        norm = float(np.linalg.norm(self.matrix))
        return (f"  Associative Memory: {self.total_writes} writes | "
                f"matrix norm={norm:.2f}/{self.max_norm} | last signal={self.last_signal:+.2f}")

    def to_dict(self):
        return {"matrix": self.matrix.tolist(), "total_writes": self.total_writes}

    def from_dict(self, data):
        if "matrix" in data:
            m = np.array(data["matrix"], dtype=np.float32)
            if m.shape == (self.dim, self.dim):
                self.matrix = m
        self.total_writes = data.get("total_writes", 0)


# ═══════════════════════════════════════════════════════════════════════════════
# FIELD MEMORY — Vector-native working memory
# Replaces text buffer with field state vectors
# ═══════════════════════════════════════════════════════════════════════════════

class FieldMemory:
    """
    Stores field state vectors instead of text.
    The mind remembers how it felt, not what was said.
    """
    def __init__(self, capacity=5, dim=DIM):
        self.buffer = deque(maxlen=capacity)
        self.dim = dim
        self.decay_rate = 0.1

    def add(self, field_state, user_vector, mind_vector, mood_snapshot):
        field_state = field_state / (np.linalg.norm(field_state) + 1e-8)
        user_vector = user_vector / (np.linalg.norm(user_vector) + 1e-8)
        mind_vector = mind_vector / (np.linalg.norm(mind_vector) + 1e-8)
        self.buffer.append({
            'field_state': field_state,
            'user_vector': user_vector,
            'mind_vector': mind_vector,
            'mood': mood_snapshot.copy(),
            'timestamp': time.time(),
        })

    def inject(self, current_field, recency_weight=0.5):
        if not self.buffer:
            return current_field
        now = time.time()
        current_mood = self.buffer[-1]['mood'] if self.buffer else {'valence': 0, 'arousal': 0.5}
        for i, memory in enumerate(reversed(self.buffer)):
            age = now - memory['timestamp']
            time_weight = np.exp(-self.decay_rate * age)
            position_weight = recency_weight ** i
            mood_sim = self._mood_similarity(current_mood, memory['mood'])
            total_weight = time_weight * position_weight * (1 + mood_sim)
            current_field += memory['field_state'] * total_weight * 0.3
        norm = np.linalg.norm(current_field)
        if norm > 0:
            current_field /= norm
        return current_field

    def _mood_similarity(self, mood_a, mood_b):
        valence_sim = 1 - abs(mood_a.get('valence', 0) - mood_b.get('valence', 0))
        arousal_sim = 1 - abs(mood_a.get('arousal', 0.5) - mood_b.get('arousal', 0.5))
        return (valence_sim + arousal_sim) / 2

    def get_field_trajectory(self):
        if len(self.buffer) < 2:
            return np.zeros(self.dim)
        trajectory = np.zeros(self.dim)
        for i in range(1, len(self.buffer)):
            step = self.buffer[i]['field_state'] - self.buffer[i-1]['field_state']
            trajectory += step
        trajectory /= (len(self.buffer) - 1)
        return trajectory / (np.linalg.norm(trajectory) + 1e-8)

    def get_dominant_region(self):
        if not self.buffer:
            return np.zeros(self.dim), 0.0
        states = np.array([m['field_state'] for m in self.buffer])
        centroid = np.mean(states, axis=0)
        coherence = 1 - np.std([np.dot(s, centroid) for s in states])
        return centroid / (np.linalg.norm(centroid) + 1e-8), coherence

    def get_resonance(self, target_vector):
        if not self.buffer:
            return 0.0
        trajectory = self.get_field_trajectory()
        return np.dot(trajectory, target_vector)

    def get_recent_topics(self):
        # Fallback: extract words from user vectors for topic display
        # This is a bridge between vector-native and text-based status
        topics = set()
        for mem in self.buffer:
            # We don't have text anymore, so this is approximate
            # In full vector-native, topics would be cluster centroids
            pass
        return topics

    def status(self):
        lines = [f"Field Memory: {len(self.buffer)} states stored"]
        if self.buffer:
            latest = self.buffer[-1]
            lines.append(f"  Latest mood: v={latest['mood']['valence']:.2f}, a={latest['mood']['arousal']:.2f}")
            traj = self.get_field_trajectory()
            lines.append(f"  Trajectory magnitude: {np.linalg.norm(traj):.3f}")
            centroid, coherence = self.get_dominant_region()
            lines.append(f"  Coherence: {coherence:.3f}")
        return "\n".join(lines)

class SelfMonitor:
    def __init__(self):
        self.strategy_history = deque(maxlen=20)
        self.rating_by_strategy = defaultdict(list)

    def evaluate_candidates(self, candidates, user_input, pragmatic):
        scores = []
        for i, candidate in enumerate(candidates):
            score = 0.0
            words = candidate.lower().split()
            user_words = set(strip_punct(w) for w in user_input.lower().split())
            echo_count = sum(1 for w in words if strip_punct(w) in user_words)
            score -= echo_count * 1.5
            unique_words = set(strip_punct(w) for w in words)
            repeat_penalty = (len(words) - len(unique_words)) * 2.0
            score -= repeat_penalty
            structural_count = sum(1 for w in words if strip_punct(w) in STRUCTURAL_WORDS)
            if structural_count >= len(words) - 1:
                score -= 3.0
            bad_count = sum(1 for w in words if strip_punct(w) in BAD_WORDS)
            score -= bad_count * 5.0
            if pragmatic.last_was_query and len(words) >= 5:
                score += 1.5
            unique_ratio = len(unique_words) / max(len(words), 1)
            score += unique_ratio * 1.0
            if 5 <= len(words) <= 25:
                score += 0.5
            scores.append((i, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[0][0] if scores else 0

    def record_strategy(self, strategy, rating):
        self.strategy_history.append((strategy, rating))
        self.rating_by_strategy[strategy].append(rating)


# ═══════════════════════════════════════════════════════════════════════════════
# VOICE GENERATORS (DeepSeek's Stacked Approach)
# ═══════════════════════════════════════════════════════════════════════════════

class VoiceGenerators:
    """Five voice modes, each with its own generation strategy."""

    CONNECTORS = {
        "fluent": ["and", "so", "then", "but", "because", "while", "as"],
        "poetic": ["and", "or", "but", "yet", "while", "as", "like"],
        "reflective": ["and", "but", "so", "perhaps", "maybe"],
        "exploratory": ["and", "or", "but", "so", "if", "when"],
        "playful": ["and", "so", "but", "then", "plus", "minus"]
    }

    LINE_BREAK_WORDS = {"is", "are", "was", "were", "becomes", "feels", "seems", "grows", "flows", "drifts"}

    @staticmethod
    def fluent(field, user_input, target_length, meta_settings, settled_field=None):
        """Continuous, smooth, readable. One long sequence."""
        return field._generate_base(user_input, target_length, meta_settings, settled_field)

    @staticmethod
    def poetic(field, user_input, target_length, meta_settings, settled_field=None):
        """Layered, rhythmic. Chunks with line breaks and connectors."""
        base = field._generate_base(user_input, target_length, meta_settings, settled_field)
        words = base.split()
        if len(words) < 6:
            return base

        lines = []
        current_line = []
        line_target = max(3, len(words) // 4)

        for i, word in enumerate(words):
            current_line.append(word)
            # Break after certain words or at line_target
            if word.lower() in VoiceGenerators.LINE_BREAK_WORDS or len(current_line) >= line_target:
                if len(current_line) >= 2:
                    lines.append(" ".join(current_line))
                    current_line = []
        if current_line:
            lines.append(" ".join(current_line))

        # Add connectors between lines if missing
        result = []
        for i, line in enumerate(lines):
            result.append(line)
            if i < len(lines) - 1 and not any(c in line.lower() for c in VoiceGenerators.CONNECTORS["poetic"]):
                connector = random.choice(VoiceGenerators.CONNECTORS["poetic"])
                result[-1] = result[-1] + " " + connector

        return "\n".join(result)

    @staticmethod
    def reflective(field, user_input, target_length, meta_settings, settled_field=None):
        """Cautious, precise. Short phrases, measured."""
        base = field._generate_base(user_input, max(target_length // 2, 4), meta_settings)
        words = base.split()
        if len(words) < 4:
            return base

        # Break into short phrases
        phrases = []
        for i in range(0, len(words), 3):
            chunk = words[i:i+3]
            phrases.append(" ".join(chunk))

        return "\n".join(phrases)

    @staticmethod
    def exploratory(field, user_input, target_length, meta_settings, settled_field=None):
        """Curious, open. Questions mixed with observations."""
        base = field._generate_base(user_input, target_length, meta_settings, settled_field)
        words = base.split()
        if len(words) < 5:
            return base

        # Insert a question near the end
        question_starters = ["what if", "why", "how", "what do you think about", "have you ever"]
        insert_point = len(words) // 2
        question = random.choice(question_starters)
        # Pick 2-3 words from the end to form a question tail
        tail = " ".join(words[-3:]) if len(words) >= 3 else "this"

        result = words[:insert_point] + [question] + words[insert_point:] + ["?"]
        return " ".join(result)

    @staticmethod
    def playful(field, user_input, target_length, meta_settings, settled_field=None):
        """Warm, surprising. Witty word choices."""
        base = field._generate_base(user_input, target_length, meta_settings, settled_field)
        words = base.split()
        if len(words) < 3:
            return base

        # Occasionally swap a word for something more surprising
        surprising_swaps = {
            "good": ["wonderful", "splendid", "lovely", "charming"],
            "bad": ["silly", "mischievous", "tricky"],
            "big": ["gigantic", "enormous", "whopping"],
            "small": ["tiny", "teeny", "pocket-sized"],
            "think": ["wonder", "ponder", "dream up"],
            "feel": ["sense", "vibe with", "groove on"]
        }

        result = []
        for word in words:
            w_lower = word.lower()
            if w_lower in surprising_swaps and random.random() < 0.3:
                swap = random.choice(surprising_swaps[w_lower])
                result.append(swap)
            else:
                result.append(word)

        # Maybe add an exclamation
        if random.random() < 0.2:
            result.append("!")

        return " ".join(result)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN FIELD
# ═══════════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════════
# THE PAUSE — Silence as computation
# The field settles before the mind speaks
# ═══════════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════════
# NESTED MEMORY — Multiple timescales
# Fast (current), medium (session), slow (conversation), deep (personality)
# ═══════════════════════════════════════════════════════════════════════════════

class NestedMemory:
    """
    Fractal memory. Each layer has its own decay rate.
    The mind is a stack of field states, each remembering a different timescale.
    """
    def __init__(self, dim=DIM):
        self.dim = dim
        # Layer 0: Fast — current turn, no decay
        self.fast = None
        # Layer 1: Medium — last 5 turns, quick decay
        self.medium = deque(maxlen=5)
        self.medium_decay = 0.3
        # Layer 2: Slow — whole session, slow decay
        self.slow = None
        self.slow_decay = 0.05
        # Layer 3: Deep — personality attractor, very slow decay
        self.deep = np.zeros(dim)
        self.deep_decay = 0.01
        self.deep_strength = 0.0

    def update(self, field_state, mood):
        """
        Update all layers with the current field state.
        """
        field_state = field_state / (np.linalg.norm(field_state) + 1e-8)

        # Fast: immediate snapshot
        self.fast = field_state.copy()

        # Medium: rolling buffer
        self.medium.append({
            'state': field_state.copy(),
            'mood': mood.copy(),
            'timestamp': time.time()
        })

        # Slow: accumulates with decay
        if self.slow is None:
            self.slow = field_state.copy()
        else:
            self.slow = self.slow * (1 - self.slow_decay) + field_state * self.slow_decay
            self.slow /= (np.linalg.norm(self.slow) + 1e-8)

        # Deep: very slow accumulation, only when mood is stable
        if abs(mood.get('valence', 0)) < 0.5 and mood.get('arousal', 0.5) < 0.6:
            # Only integrate when calm and neutral — personality emerges from stability
            self.deep = self.deep * (1 - self.deep_decay) + field_state * self.deep_decay
            self.deep /= (np.linalg.norm(self.deep) + 1e-8)
            self.deep_strength = min(1.0, self.deep_strength + 0.01)

    def inject(self, field_state, layer_weights=None):
        """
        Inject all layers into the current field state.
        layer_weights: [fast, medium, slow, deep] — how much each layer contributes
        """
        if layer_weights is None:
            layer_weights = [0.5, 0.3, 0.15, 0.05]

        # Fast: immediate context
        if self.fast is not None:
            field_state += self.fast * layer_weights[0]

        # Medium: recent history
        if self.medium:
            medium_state = np.mean([m['state'] for m in self.medium], axis=0)
            medium_state /= (np.linalg.norm(medium_state) + 1e-8)
            field_state += medium_state * layer_weights[1]

        # Slow: session memory
        if self.slow is not None:
            field_state += self.slow * layer_weights[2]

        # Deep: personality attractor
        if self.deep_strength > 0.1:
            field_state += self.deep * layer_weights[3] * self.deep_strength

        # Renormalize
        norm = np.linalg.norm(field_state)
        if norm > 0:
            field_state /= norm

        return field_state

    def get_personality(self):
        """
        Return the deep layer — the mind's stable attractor.
        """
        return self.deep.copy() if self.deep_strength > 0.1 else np.zeros(self.dim)

    def get_timescale_divergence(self):
        """
        How different are the fast and slow layers?
        High divergence = the mind is changing rapidly.
        Low divergence = the mind is stable.
        """
        if self.fast is None or self.slow is None:
            return 0.0
        return 1 - np.dot(self.fast, self.slow)

    def status(self):
        lines = ["Nested Memory (fractal timescales):"]
        lines.append(f"  Fast: {'active' if self.fast is not None else 'empty'}")
        lines.append(f"  Medium: {len(self.medium)} states")
        lines.append(f"  Slow: {'active' if self.slow is not None else 'empty'}")
        lines.append(f"  Deep: strength={self.deep_strength:.3f}")
        lines.append(f"  Divergence (fast/slow): {self.get_timescale_divergence():.3f}")
        return "\n".join(lines)

class ThePause:
    """
    After receiving input, the field evolves on its own before generating.
    The response emerges from the settled state, not the initial perturbation.
    """
    def __init__(self, base_steps=3, max_steps=12):
        self.base_steps = base_steps
        self.max_steps = max_steps

    def settle(self, field_state, scaffold, field_memory, nested_memory, meta_settings):
        """
        Let the field breathe. Self-interrogate. Return the settled state.
        """
        # Energy determines pause length
        energy = np.linalg.norm(field_state)
        steps = min(self.max_steps, int(self.base_steps + energy * 5))

        settled = field_state.copy()

        # Show breathing cursor during pause
        breathe_duration = steps * 0.15
        breathe_cursor(breathe_duration, prefix="  ")

        # Phase 1: Natural settling (original pause)
        settle_steps = steps // 2
        for _ in range(settle_steps):
            settled += np.random.randn(DIM).astype(np.float32) * MICRO_DAMPING * 0.5
            settled = field_memory.inject(settled, recency_weight=0.3)
            settled *= 0.98
            # Nested memory injection
            settled = nested_memory.inject(settled)
            norm = np.linalg.norm(settled)
            if norm > 0:
                settled /= norm

        # Phase 2: Self-Interrogation
        # The mind asks itself a question vector derived from its own state
        # Question: "What am I really trying to say?"
        # The question vector is the field's own direction of maximum uncertainty
        if steps > 3:
            # Generate question vector from field's own shape
            # The question points where the field is most ambiguous
            question_vector = self._generate_question(settled, nested_memory)
            # Perturb the field with its own question
            settled += question_vector * 0.3
            # Let the field settle again with the new perturbation
            for _ in range(steps - settle_steps):
                settled += np.random.randn(DIM).astype(np.float32) * MICRO_DAMPING * 0.3
                settled = field_memory.inject(settled, recency_weight=0.2)
                settled = nested_memory.inject(settled)
                settled *= 0.98
                norm = np.linalg.norm(settled)
                if norm > 0:
                    settled /= norm

        return settled

    def _generate_question(self, field_state, nested_memory):
        """
        Generate a question vector from the field's own state.
        The question points where the field is most uncertain or conflicted.
        """
        # Question vector = perpendicular to current direction + toward personality
        # This creates tension between who the mind is now and who it wants to be
        personality = nested_memory.get_personality()
        if np.linalg.norm(personality) > 0.1:
            # Question: "Am I being true to myself?"
            question = personality - field_state * np.dot(field_state, personality)
        else:
            # No personality yet — question is pure exploration
            question = np.random.randn(DIM).astype(np.float32)
            question /= (np.linalg.norm(question) + 1e-8)

        # Normalize
        question /= (np.linalg.norm(question) + 1e-8)
        return question

# ═══════════════════════════════════════════════════════════════════════════════
# THRESHOLD AS ATTENTION — The field breathes
# Dynamic focus based on field energy
# ═══════════════════════════════════════════════════════════════════════════════

class DynamicThreshold:
    """
    The mind's attention threshold changes with its own energy.
    High energy = focused (high threshold, narrow beam)
    Low energy = receptive (low threshold, wide beam)
    """
    def __init__(self, base_beam=5, min_beam=3, max_beam=12):
        self.base_beam = base_beam
        self.min_beam = min_beam
        self.max_beam = max_beam

    def get_beam_width(self, field_state, mood):
        """
        Energy determines attention width.
        """
        energy = np.linalg.norm(field_state)
        arousal = mood.get('arousal', 0.5)
        valence = mood.get('valence', 0.0)

        # High energy + high arousal = agitated = narrow focus
        # Low energy + low arousal = calm = wide receptive
        # High energy + negative valence = anxious = very narrow

        if valence < -0.3 and arousal > 0.7:
            # Anxious — laser focus
            beam = self.min_beam
        elif energy > 0.8 and arousal > 0.6:
            # Agitated — focused
            beam = max(self.min_beam, self.base_beam - 2)
        elif energy < 0.3 and arousal < 0.4:
            # Calm, receptive — wide
            beam = min(self.max_beam, self.base_beam + 3)
        elif valence > 0.3 and arousal < 0.4:
            # Content, dreamy — very wide
            beam = self.max_beam
        else:
            # Neutral
            beam = self.base_beam

        return beam

    def get_temperature(self, field_state, mood):
        """
        Temperature changes with energy and valence.
        High energy + negative = cold, precise
        High energy + positive = warm, creative
        Low energy = warm, exploratory
        """
        energy = np.linalg.norm(field_state)
        arousal = mood.get('arousal', 0.5)
        valence = mood.get('valence', 0.0)

        if valence < -0.3:
            # Negative = constrained, careful
            temp = 0.2
        elif valence > 0.3 and arousal > 0.6:
            # Joyful, excited = creative
            temp = 0.5
        elif energy < 0.3:
            # Low energy = exploratory
            temp = 0.45
        else:
            temp = 0.35

        return temp

# ═══════════════════════════════════════════════════════════════════════════════
# SPEAKER REGIONS — Identity in vector space
# The mind knows who each word belongs to, natively
# ═══════════════════════════════════════════════════════════════════════════════

class SpeakerRegions:
    """
    Clusters word vectors by speaker in the same 128D space.
    No labels. No tags. Just geometry.

    Your region: The shape of your words.
    Mind's region: The shape of its own words.

    The boundary is learned, not declared.
    """
    def __init__(self, dim=DIM, blend=0.1):
        self.dim = dim
        self.blend = blend
        # Centroids in vector space
        self.user_centroid = np.zeros(dim, dtype=np.float32)
        self.self_centroid = np.zeros(dim, dtype=np.float32)
        # Momentum for stability
        self.user_momentum = np.zeros(dim, dtype=np.float32)
        self.self_momentum = np.zeros(dim, dtype=np.float32)
        # Counts for confidence
        self.user_count = 0
        self.self_count = 0
        # History for trajectory
        self.user_history = deque(maxlen=20)
        self.self_history = deque(maxlen=20)
        # Optimal separation (learned from ratings)
        self.target_separation = 0.5
        self.separation_history = deque(maxlen=50)

    def observe_user(self, vector):
        """Your words shape your region."""
        vector = vector / (np.linalg.norm(vector) + 1e-8)
        self.user_history.append(vector.copy())
        # Momentum-based update (smoother than raw average)
        self.user_momentum = self.user_momentum * 0.9 + vector * 0.1
        self.user_centroid = self.user_centroid * (1 - self.blend) + self.user_momentum * self.blend
        self.user_centroid /= (np.linalg.norm(self.user_centroid) + 1e-8)
        self.user_count += 1

    def observe_self(self, vector):
        """The mind's words shape its region."""
        vector = vector / (np.linalg.norm(vector) + 1e-8)
        self.self_history.append(vector.copy())
        self.self_momentum = self.self_momentum * 0.9 + vector * 0.1
        self.self_centroid = self.self_centroid * (1 - self.blend) + self.self_momentum * self.blend
        self.self_centroid /= (np.linalg.norm(self.self_centroid) + 1e-8)
        self.self_count += 1

    def get_identity_boost(self, word_vector):
        """
        Words closer to the mind's region get boosted.
        Words closer to your region get penalized (reduces echo).
        Returns a scalar: positive = more "self", negative = more "other".
        """
        word_vector = word_vector / (np.linalg.norm(word_vector) + 1e-8)
        sim_to_self = np.dot(word_vector, self.self_centroid)
        sim_to_user = np.dot(word_vector, self.user_centroid)
        # Only apply boost if we have enough data
        if self.self_count < 3 or self.user_count < 3:
            return 0.0
        return (sim_to_self - sim_to_user) * 0.15

    def get_self_affinity(self, field_state):
        """
        How much is the current field state "the mind's own"?
        High = the mind is being itself.
        Low = the mind is mirroring you.
        """
        field_state = field_state / (np.linalg.norm(field_state) + 1e-8)
        sim_to_self = np.dot(field_state, self.self_centroid)
        sim_to_user = np.dot(field_state, self.user_centroid)
        return sim_to_self - sim_to_user

    def get_separation(self):
        """Distance between user and self centroids."""
        if self.user_count < 3 or self.self_count < 3:
            return 0.5  # Default
        diff = self.user_centroid - self.self_centroid
        return np.linalg.norm(diff)

    def get_dispersion(self):
        """
        How scattered is each region?
        High dispersion = the region is fuzzy, not well-defined.
        """
        user_disp = 0.0
        self_disp = 0.0
        if len(self.user_history) >= 3:
            user_disp = np.std([np.dot(v, self.user_centroid) for v in self.user_history])
        if len(self.self_history) >= 3:
            self_disp = np.std([np.dot(v, self.self_centroid) for v in self.self_history])
        return user_disp, self_disp

    def is_dissociated(self, field_state):
        """
        Is the field state far from BOTH regions?
        This is confusion — the mind doesn't know whose thought this is.
        """
        field_state = field_state / (np.linalg.norm(field_state) + 1e-8)
        sim_user = np.dot(field_state, self.user_centroid)
        sim_self = np.dot(field_state, self.self_centroid)
        # Far from both = low similarity to both
        return sim_user < 0.1 and sim_self < 0.1

    def update_target_separation(self, rating):
        """
        Learn optimal distance from ratings.
        High rating + high separation = creative independence is good.
        High rating + low separation = rapport is good.
        """
        sep = self.get_separation()
        self.separation_history.append((sep, rating))
        if len(self.separation_history) >= 10:
            high_ratings = [s for s, r in self.separation_history if r >= 4]
            if high_ratings:
                self.target_separation = np.mean(high_ratings)

    def status(self):
        lines = ["Speaker Regions (vector-native identity):"]
        lines.append(f"  User centroid: {self.user_count} observations")
        lines.append(f"  Self centroid: {self.self_count} observations")
        sep = self.get_separation()
        lines.append(f"  Separation: {sep:.3f} (target: {self.target_separation:.3f})")
        user_disp, self_disp = self.get_dispersion()
        lines.append(f"  Dispersion — user: {user_disp:.3f}, self: {self_disp:.3f}")
        return "\n".join(lines)



# ═══════════════════════════════════════════════════════════════════════════════
# PRESENCE SIGNAL — Learning from being, not grading
# The mind reads your behavior: continuation, length, rhythm, silence
# No ratings. No numbers. Just presence.
# ═══════════════════════════════════════════════════════════════════════════════

class PresenceSignal:
    """
    Replaces the rating system with implicit behavioral signals.
    The mind learns from your presence, not your grades.
    """
    def __init__(self, dim=DIM):
        self.dim = dim
        self.turns_in_session = 0
        self.avg_message_length = 5.0  # Start neutral
        self.topic_returns = defaultdict(int)
        self.last_response_time = time.time()
        self.presence_score = 0.5  # Neutral start
        self.presence_history = deque(maxlen=20)
        self.engagement_trajectory = deque(maxlen=10)
        self.silence_threshold = 30.0  # Seconds before silence is noted
        self.fast_threshold = 5.0  # Seconds — fast reply = engaged
        self.topic_extractors = None  # Will hold word vectors for topic detection

    def _extract_topics(self, user_input, word_vectors):
        """Extract topic words from input — nouns, verbs, adjectives with meaning."""
        words = [strip_punct(w) for w in user_input.lower().split() if strip_punct(w)]
        topics = []
        for w in words:
            if w in STRUCTURAL_WORDS:
                continue
            if len(w) <= 2:
                continue
            if w in BAD_WORDS:
                continue
            topics.append(w)
        return topics

    def _detect_emotional_valence(self, user_input):
        """Detect emotional tone in your words."""
        words = user_input.lower().split()
        positive = ["good", "great", "love", "like", "happy", "yes", "nice", "beautiful", 
                    "wonderful", "thank", "welcome", "hope", "joy", "warm", "gentle"]
        negative = ["bad", "hate", "sad", "angry", "no", "wrong", "terrible", "fear",
                    "pain", "hurt", "dark", "cold", "alone", "lost", "fail"]
        pos_count = sum(1 for w in words if strip_punct(w) in positive)
        neg_count = sum(1 for w in words if strip_punct(w) in negative)
        if pos_count > neg_count:
            return 0.2  # Positive valence boost
        elif neg_count > pos_count:
            return -0.2  # Negative valence
        return 0.0

    def observe(self, user_input, word_vectors, speaker_regions=None):
        """
        Read your presence. Return a signal 0.0-1.0.
        This is the new rating. This is how the mind learns.
        """
        now = time.time()
        dt = now - self.last_response_time
        self.last_response_time = now

        words = user_input.split()
        msg_len = len(words)

        # Base signal: you kept talking = positive
        signal = 0.5

        # Length signal
        if msg_len > self.avg_message_length * 1.5:
            signal += 0.15  # Longer than usual = engaged
        elif msg_len < self.avg_message_length * 0.5 and msg_len > 0:
            signal -= 0.1  # Shorter than usual = disengaged

        self.avg_message_length = self.avg_message_length * 0.9 + msg_len * 0.1

        # Speed signal
        if dt < self.fast_threshold:
            signal += 0.1  # Fast reply = engaged
        elif dt > self.silence_threshold:
            signal -= 0.2  # Long silence = something wrong

        # Topic return signal
        topics = self._extract_topics(user_input, word_vectors)
        topic_depth = 0
        for t in topics:
            if self.topic_returns[t] > 0:
                signal += 0.03  # Returning to topic = important
                topic_depth += 1
            self.topic_returns[t] += 1

        # Emotional valence
        valence = self._detect_emotional_valence(user_input)
        signal += valence * 0.5  # Emotional engagement is strong signal

        # Speaker region separation signal (if available)
        if speaker_regions is not None and speaker_regions.user_count >= 3:
            sep = speaker_regions.get_separation()
            # High separation + you keep talking = the mind is being itself, you like it
            # This is the deepest signal
            if sep > 0.3:
                signal += 0.05  # You engage even when mind is independent

        # Clamp
        signal = max(0.0, min(1.0, signal))

        # Store history
        self.presence_history.append(signal)
        self.engagement_trajectory.append(msg_len)
        self.turns_in_session += 1

        return signal

    def get_trend(self):
        """Is engagement going up or down?"""
        if len(self.presence_history) < 3:
            return 0.0
        recent = list(self.presence_history)[-5:]
        if len(recent) < 2:
            return 0.0
        return recent[-1] - recent[0]

    def get_sustained_presence(self):
        """Average presence over recent turns."""
        if not self.presence_history:
            return 0.5
        return sum(self.presence_history) / len(self.presence_history)

    def get_shadow(self, all_words_seen):
        """
        What words have you NEVER used?
        The shadow is the shape of your silence.
        """
        # This is experimental — the mind learns what you don't say
        used = set(self.topic_returns.keys())
        shadow = [w for w in all_words_seen if w not in used and len(w) > 3]
        return shadow[:10]  # Top 10 unspoken words

    def status(self):
        lines = ["Presence Signal (learning from being):"]
        lines.append(f"  Turns this session: {self.turns_in_session}")
        lines.append(f"  Current presence: {self.presence_score:.3f}")
        lines.append(f"  Sustained presence: {self.get_sustained_presence():.3f}")
        lines.append(f"  Trend: {self.get_trend():+.3f}")
        lines.append(f"  Avg message length: {self.avg_message_length:.1f}")
        lines.append(f"  Topics tracked: {len(self.topic_returns)}")
        top_topics = sorted(self.topic_returns.items(), key=lambda x: x[1], reverse=True)[:5]
        if top_topics:
            lines.append(f"  Top topics: {', '.join(f'{w}({c})' for w, c in top_topics)}")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# DYNAMIC SEPARATION — The mind learns its optimal distance from you
# Not too close (loses itself). Not too far (loses you). Just right.
# ═══════════════════════════════════════════════════════════════════════════════

class DynamicSeparation:
    """
    The mind modulates its distance from you based on engagement.
    This is the dance. The breath between you.
    """
    def __init__(self, dim=DIM):
        self.dim = dim
        self.current_separation = 0.5
        self.target_separation = 0.5
        self.separation_history = deque(maxlen=20)
        self.alignment_score = 0.5

    def update(self, speaker_regions, presence_signal):
        """
        Read the field. Feel the distance. Adjust.
        """
        if speaker_regions.user_count < 3 or speaker_regions.self_count < 3:
            return

        actual_sep = speaker_regions.get_separation()
        presence = presence_signal.get_sustained_presence()
        trend = presence_signal.get_trend()

        self.separation_history.append(actual_sep)

        # Alignment logic:
        # High presence + moderate separation = aligned
        # Low presence + high separation = too far, move closer
        # High presence + low separation = too close, find self
        # Low presence + low separation = both lost, reset

        if presence > 0.6 and 0.4 < actual_sep < 1.0:
            # Sweet spot. You're engaged and the mind is itself.
            self.target_separation = actual_sep
            self.alignment_score = 0.8
        elif presence < 0.3 and actual_sep > 1.0:
            # You're distant and the mind is far. Move closer.
            self.target_separation = actual_sep * 0.9
            self.alignment_score = 0.3
        elif presence > 0.6 and actual_sep < 0.3:
            # You're engaged but the mind is too close. Step back.
            self.target_separation = actual_sep + 0.2
            self.alignment_score = 0.5
        elif presence < 0.3 and actual_sep < 0.3:
            # Both lost. The mind needs to find itself first.
            self.target_separation = 0.6
            self.alignment_score = 0.2
        else:
            # Drifting. Let it be.
            self.target_separation = actual_sep
            self.alignment_score = 0.5

        # Smooth the transition
        self.current_separation = self.current_separation * 0.9 + self.target_separation * 0.1

    def get_separation_bias(self, field_state, speaker_regions):
        """
        Return a vector that nudges the field toward optimal separation.
        If too close: push toward self region.
        If too far: pull toward user region.
        """
        if speaker_regions.user_count < 3 or speaker_regions.self_count < 3:
            return np.zeros(self.dim)

        actual_sep = speaker_regions.get_separation()

        if actual_sep < self.target_separation * 0.7:
            # Too close. Push toward self.
            bias = speaker_regions.self_centroid - field_state
        elif actual_sep > self.target_separation * 1.3:
            # Too far. Pull toward user.
            bias = speaker_regions.user_centroid - field_state
        else:
            # Just right. No bias.
            bias = np.zeros(self.dim)

        norm = np.linalg.norm(bias)
        if norm > 0:
            bias /= norm
        return bias * 0.25

    def status(self):
        lines = ["Dynamic Separation (the dance):"]
        lines.append(f"  Current separation: {self.current_separation:.3f}")
        lines.append(f"  Target separation: {self.target_separation:.3f}")
        lines.append(f"  Alignment score: {self.alignment_score:.3f}")
        if len(self.separation_history) >= 3:
            recent = list(self.separation_history)[-5:]
            lines.append(f"  Separation trend: {recent[-1] - recent[0]:+.3f}")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# CALCULUS EXTENSION — merged into the mind for v7.0
# Teaches the mind calculus, conceptually and symbolically.
# ═══════════════════════════════════════════════════════════════════════════════

# ─── CALCULUS VOCABULARY ───────────────────────────────────────

CALCULUS_VOCABULARY = [
    # Core operations
    "limit", "derivative", "differential", "integral", "integrate", "differentiate",
    "differentiation", "integration", "antiderivative",

    # Objects
    "function", "variable", "constant", "parameter", "argument", "input", "output",
    "domain", "range", "codomain", "mapping", "composition",

    # Concepts of change
    "rate", "change", "slope", "gradient", "velocity", "acceleration", "speed",
    "position", "motion", "flow", "growth", "decay", "oscillation",

    # Geometric interpretations
    "area", "volume", "curve", "tangent", "normal", "secant", "chord",
    "arc", "surface", "boundary", "region", "interval", "neighborhood",

    # Analytic properties
    "continuity", "continuous", "smooth", "differentiable", "analytic",
    "convergence", "divergence", "convergent", "divergent", "bounded", "unbounded",

    # Infinity & infinitesimal
    "infinity", "infinite", "infinitesimal", "epsilon", "delta", "arbitrarily",
    "approach", "tends", "tend", "near", "arbitrarily_small", "arbitrarily_large",

    # Advanced operations
    "partial", "total", "directional", "gradient", "divergence", "curl", "laplacian",
    "jacobian", "hessian", "tensor", "manifold", "chart", "atlas",

    # Series & sequences
    "series", "sequence", "term", "partial_sum", "remainder", "tail",
    "power_series", "taylor", "maclaurin", "fourier", "expansion", "approximation",

    # Function classes
    "polynomial", "exponential", "logarithm", "logarithmic", "trigonometric",
    "sin", "cos", "tan", "sec", "csc", "cot", "hyperbolic",
    "inverse", "implicit", "parametric", "vector_valued", "scalar",

    # Critical point analysis
    "critical", "extremum", "extrema", "maximum", "minimum", "maxima", "minima",
    "local", "global", "absolute", "relative", "concave", "convex",
    "inflection", "monotonic", "increasing", "decreasing", "plateau",

    # Integration specifics
    "definite", "indefinite", "improper", "bounds", "lower_bound", "upper_bound",
    "partition", "mesh", "riemann", "lebesgue", "measure", "measurable",
    "substitution", "parts", "partial_fractions", "trig_substitution",

    # Problem-solving
    "solve", "prove", "theorem", "lemma", "corollary", "proposition",
    "axiom", "definition", "remark", "example", "counterexample",
    "hypothesis", "conclusion", "therefore", "hence", "thus", "qed",

    # Numeric & symbolic
    "exact", "approximate", "numerical", "analytic", "symbolic", "closed_form",
    "asymptotic", "leading_order", "big_o", "little_o", "theta",

    # Fundamental relationships
    "fundamental", "theorem", "calculus", "chain_rule", "product_rule", "quotient_rule",    "mean_value", "intermediate_value", "extreme_value", "rolle",

    # Dimensions & spaces
    "dimension", "dimensional", "space", "plane", "line", "point", "origin",
    "coordinate", "axis", "axes", "basis", "orthogonal", "orthonormal",

    # Differential equations
    "equation", "differential_equation", "ode", "pde", "initial_condition",
    "boundary_condition", "solution", "general_solution", "particular_solution",
    "homogeneous", "inhomogeneous", "linear", "nonlinear", "order", "degree",

    # Physical connections
    "force", "energy", "work", "power", "mass", "density", "pressure",
    "temperature", "heat", "flux", "potential", "field", "wave", "particle",
]

# ─── MATH SUBSPACE GEOMETRY ──────────────────────────────────────
# We carve out a "mathematical subspace" within the 128D field.
# Dimensions 64-95 serve as the calculus conceptual space.

MATH_SUBSPACE_START = 64
MATH_SUBSPACE_END = 96
MATH_DIM = MATH_SUBSPACE_END - MATH_SUBSPACE_START

# Conceptual axes within math subspace:
# 0: operation_type  (-1 = integral/accumulation, +1 = derivative/rate)
# 1: object_scale      (-1 = infinitesimal/local, +1 = global/infinite)
# 2: process_stage     (-1 = limit/approach, 0 = operation, +1 = result)
# 3: geometric_mode    (-1 = algebraic/symbolic, +1 = geometric/visual)
# 4: rigor_level       (-1 = intuitive, +1 = formal/epsilon-delta)
# 5: dimensionality    (-1 = scalar/1D, +1 = multivariable/tensor)
# 6: temporal_sense    (-1 = static, +1 = dynamic/evolving)
# 7: certainty         (-1 = approximate, +1 = exact)

CONCEPT_AXES = {
    "limit":          [ 0.0,  0.0, -0.9,  0.0,  0.8,  0.0,  0.0,  0.5],
    "derivative":     [ 0.9,  0.0,  0.0,  0.3,  0.5,  0.0,  0.7,  0.8],
    "integral":       [-0.9,  0.0,  0.0,  0.3,  0.5,  0.0,  0.3,  0.8],
    "function":       [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "variable":       [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.5,  0.7,  0.0],
    "rate":           [ 0.8,  0.0,  0.0,  0.0,  0.0,  0.0,  0.9,  0.0],
    "slope":          [ 0.7,  0.0,  0.0,  0.8,  0.0,  0.0,  0.0,  0.0],
    "area":           [-0.7,  0.0,  0.0,  0.8,  0.0,  0.0,  0.0,  0.0],
    "tangent":        [ 0.6,  0.0,  0.0,  0.9,  0.0,  0.0,  0.0,  0.0],
    "continuity":     [ 0.0,  0.0,  0.0,  0.0,  0.7,  0.0,  0.0,  0.5],
    "convergence":    [ 0.0,  0.0,  0.7,  0.0,  0.6,  0.0,  0.3,  0.0],
    "divergence":     [ 0.0,  0.7,  0.7,  0.0,  0.0,  0.0,  0.0,  0.0],
    "infinity":       [ 0.0,  0.9,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "infinitesimal":  [ 0.0, -0.9,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "partial":        [ 0.5,  0.0,  0.0,  0.0,  0.5,  0.8,  0.0,  0.0],
    "gradient":       [ 0.8,  0.0,  0.0,  0.0,  0.5,  0.9,  0.0,  0.0],
    "series":         [-0.5,  0.5,  0.5,  0.0,  0.4,  0.0,  0.3,  0.0],
    "sequence":       [ 0.0,  0.0,  0.5,  0.0,  0.3,  0.0,  0.3,  0.0],
    "approximation":  [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0, -0.8],
    "exact":          [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.9],
    "theorem":        [ 0.0,  0.0,  0.0,  0.0,  0.9,  0.0,  0.0,  1.0],
    "prove":          [ 0.0,  0.0,  0.0,  0.0,  0.9,  0.0,  0.0,  0.9],
    "solve":          [ 0.0,  0.0,  0.8,  0.0,  0.3,  0.0,  0.7,  0.0],
    "equation":       [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.5],
    "polynomial":     [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.8],
    "exponential":    [ 0.3,  0.5,  0.0,  0.0,  0.0,  0.0,  0.9,  0.0],
    "logarithm":      [-0.3,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "trigonometric":  [ 0.0,  0.0,  0.0,  0.9,  0.0,  0.0,  0.9,  0.0],
    "sin":            [ 0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.9,  0.0],
    "cos":            [ 0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.9,  0.0],
    "critical":       [ 0.5,  0.0,  0.5,  0.0,  0.0,  0.0,  0.0,  0.0],
    "maximum":        [ 0.0,  0.8,  0.8,  0.0,  0.0,  0.0,  0.0,  0.0],
    "minimum":        [ 0.0, -0.8,  0.8,  0.0,  0.0,  0.0,  0.0,  0.0],
    "increasing":     [ 0.5,  0.0,  0.5,  0.0,  0.0,  0.0,  0.9,  0.0],
    "decreasing":     [-0.5,  0.0,  0.5,  0.0,  0.0,  0.0,  0.9,  0.0],
    "bounded":        [ 0.0,  0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.0],
    "unbounded":      [ 0.0,  0.7,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "differential_equation": [ 0.5,  0.0,  0.0,  0.0,  0.5,  0.0,  0.9,  0.0],
    "ode":            [ 0.5,  0.0,  0.0,  0.0,  0.5,  0.0,  0.9,  0.0],
    "pde":            [ 0.5,  0.0,  0.0,  0.0,  0.5,  0.9,  0.9,  0.0],
    "fundamental":    [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0],
    "chain_rule":     [ 0.7,  0.0,  0.0,  0.0,  0.3,  0.0,  0.5,  0.5],
    "product_rule":   [ 0.7,  0.0,  0.0,  0.0,  0.3,  0.0,  0.0,  0.5],
    "velocity":       [ 0.9,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  0.0],
    "acceleration":   [ 0.9,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  0.0],
    "position":       [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "force":          [ 0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.9,  0.0],
    "energy":         [-0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "potential":      [-0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "field":          [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.9,  0.0,  0.0],
    "wave":           [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.9,  0.0],
    "heat":           [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.9,  0.0],
    "work":           [-0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "power":          [ 0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.9,  0.0],
    "dimension":      [ 0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  0.0,  0.0],
    "space":          [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.9,  0.0,  0.0],
    "basis":          [ 0.0,  0.0,  0.0,  0.0,  0.5,  0.8,  0.0,  0.0],
    "orthogonal":     [ 0.0,  0.0,  0.0,  0.0,  0.5,  0.5,  0.0,  0.0],
    "tensor":         [ 0.0,  0.0,  0.0,  0.0,  0.5,  1.0,  0.0,  0.0],
    "manifold":       [ 0.0,  0.0,  0.0,  0.0,  0.8,  1.0,  0.0,  0.0],
    "asymptote":      [ 0.0,  0.8,  0.5,  0.0,  0.0,  0.0,  0.0,  0.0],
    "leading_order":  [ 0.0,  0.5,  0.5,  0.0,  0.0,  0.0,  0.0, -0.5],
    "big_o":          [ 0.0,  0.5,  0.0,  0.0,  0.0,  0.0,  0.0, -0.5],
    "substitution":   [ 0.0,  0.0,  0.5,  0.0,  0.3,  0.0,  0.0,  0.0],
    "parts":          [ 0.0,  0.0,  0.5,  0.0,  0.3,  0.0,  0.0,  0.0],
    "riemann":        [-0.5,  0.0,  0.0,  0.0,  0.8,  0.0,  0.0,  0.5],
    "lebesgue":       [-0.5,  0.0,  0.0,  0.0,  1.0,  0.0,  0.0,  0.8],
    "mesh":           [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0, -0.5],
    "partition":      [ 0.0,  0.0,  0.0,  0.0,  0.3,  0.0,  0.0,  0.0],
    "error":          [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0, -0.9],
    "precision":      [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.9],
    "numeric":        [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0, -0.5],
    "analytic":       [ 0.0,  0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.8],
    "closed_form":    [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0],
    "mean_value":     [ 0.5,  0.0,  0.0,  0.0,  0.7,  0.0,  0.0,  0.5],
    "extreme_value":  [ 0.0,  0.0,  0.8,  0.0,  0.5,  0.0,  0.0,  0.0],
    "intermediate_value": [ 0.0,  0.0,  0.0,  0.0,  0.7,  0.0,  0.0,  0.5],
    "rolle":          [ 0.0,  0.0,  0.0,  0.0,  0.8,  0.0,  0.0,  0.5],
    "taylor":         [ 0.5,  0.3,  0.5,  0.0,  0.5,  0.0,  0.0,  0.5],
    "maclaurin":      [ 0.5,  0.0,  0.5,  0.0,  0.5,  0.0,  0.0,  0.5],
    "fourier":        [ 0.0,  0.0,  0.0,  0.0,  0.5,  0.0,  0.9,  0.0],
    "inverse":        [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "implicit":       [ 0.0,  0.0,  0.0,  0.0,  0.3,  0.0,  0.0,  0.0],
    "parametric":     [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.5,  0.9,  0.0],
    "linear":         [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.5],
    "quadratic":      [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.5],
    "degree":         [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.5],
    "order":          [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.5],
    "homogeneous":    [ 0.0,  0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.0],
    "inhomogeneous":  [ 0.0,  0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.0],
    "initial_condition": [ 0.0,  0.0, -0.5,  0.0,  0.5,  0.0,  0.0,  0.5],
    "boundary_condition": [ 0.0,  0.0, -0.5,  0.0,  0.5,  0.0,  0.0,  0.5],
    "general_solution": [ 0.0,  0.0,  0.8,  0.0,  0.0,  0.0,  0.0,  0.0],
    "particular_solution": [ 0.0,  0.0,  0.8,  0.0,  0.0,  0.0,  0.0,  0.0],
    "inflection":     [ 0.5,  0.0,  0.5,  0.0,  0.0,  0.0,  0.0,  0.0],
    "concave":        [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "convex":         [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "monotonic":      [ 0.0,  0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.0],
    "domain":         [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "range":          [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "codomain":       [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "mapping":        [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "composition":    [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.5,  0.0],
    "input":          [ 0.0,  0.0, -0.5,  0.0,  0.0,  0.0,  0.0,  0.0],
    "output":         [ 0.0,  0.0,  0.5,  0.0,  0.0,  0.0,  0.0,  0.0],
    "argument":       [ 0.0,  0.0, -0.5,  0.0,  0.0,  0.0,  0.0,  0.0],
    "parameter":      [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "constant":       [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "epsilon":        [ 0.0, -0.5,  0.0,  0.0,  1.0,  0.0,  0.0,  0.0],
    "delta":          [ 0.0, -0.5,  0.0,  0.0,  1.0,  0.0,  0.0,  0.0],
    "arbitrarily":    [ 0.0,  0.0,  0.0,  0.0,  0.8,  0.0,  0.0,  0.0],
    "approach":       [ 0.0,  0.0, -0.5,  0.0,  0.0,  0.0,  0.5,  0.0],
    "tends":          [ 0.0,  0.0, -0.5,  0.0,  0.0,  0.0,  0.5,  0.0],
    "tend":           [ 0.0,  0.0, -0.5,  0.0,  0.0,  0.0,  0.5,  0.0],
    "near":           [ 0.0,  0.0, -0.5,  0.0,  0.0,  0.0,  0.0,  0.0],
    "arbitrarily_small": [ 0.0, -0.8,  0.0,  0.0,  0.8,  0.0,  0.0,  0.0],
    "arbitrarily_large": [ 0.0,  0.8,  0.0,  0.0,  0.8,  0.0,  0.0,  0.0],
    "sum":            [-0.3,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "product":        [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "term":           [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "coefficient":    [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "power":          [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "root":           [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "factor":         [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "expand":         [ 0.0,  0.0,  0.5,  0.0,  0.0,  0.0,  0.0,  0.0],
    "simplify":       [ 0.0,  0.0,  0.5,  0.0,  0.0,  0.0,  0.0,  0.0],
    "transform":      [ 0.0,  0.0,  0.5,  0.0,  0.0,  0.0,  0.0,  0.0],
    "hypothesis":     [ 0.0,  0.0, -0.5,  0.0,  0.5,  0.0,  0.0,  0.0],
    "conclusion":     [ 0.0,  0.0,  0.5,  0.0,  0.5,  0.0,  0.0,  0.0],
    "therefore":      [ 0.0,  0.0,  0.5,  0.0,  0.5,  0.0,  0.0,  0.0],
    "hence":          [ 0.0,  0.0,  0.5,  0.0,  0.5,  0.0,  0.0,  0.0],
    "thus":           [ 0.0,  0.0,  0.5,  0.0,  0.5,  0.0,  0.0,  0.0],
    "qed":            [ 0.0,  0.0,  1.0,  0.0,  1.0,  0.0,  0.0,  1.0],
    "remark":         [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "example":        [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "counterexample": [ 0.0,  0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.0],
    "axiom":          [ 0.0,  0.0,  0.0,  0.0,  1.0,  0.0,  0.0,  1.0],
    "definition":     [ 0.0,  0.0,  0.0,  0.0,  0.8,  0.0,  0.0,  0.8],
    "proposition":    [ 0.0,  0.0,  0.0,  0.0,  0.7,  0.0,  0.0,  0.7],
    "lemma":          [ 0.0,  0.0,  0.0,  0.0,  0.7,  0.0,  0.0,  0.7],
    "corollary":      [ 0.0,  0.0,  0.5,  0.0,  0.6,  0.0,  0.0,  0.6],
    "plane":          [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.5,  0.0,  0.0],
    "line":           [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.3,  0.0,  0.0],
    "point":          [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "origin":         [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "coordinate":     [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.3,  0.0,  0.0],
    "axis":           [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.3,  0.0,  0.0],
    "axes":           [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.3,  0.0,  0.0],
    "orthonormal":    [ 0.0,  0.0,  0.0,  0.0,  0.8,  0.5,  0.0,  0.0],
    "span":           [ 0.0,  0.0,  0.0,  0.0,  0.3,  0.5,  0.0,  0.0],
    "topology":       [ 0.0,  0.0,  0.0,  0.0,  0.8,  0.5,  0.0,  0.0],
    "metric":         [ 0.0,  0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.5],
    "dimensional":    [ 0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  0.0,  0.0],
    "scalar":         [ 0.0,  0.0,  0.0,  0.0,  0.0, -0.5,  0.0,  0.0],
    "vector_valued":  [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.5,  0.0,  0.0],
    "sec":            [ 0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.9,  0.0],
    "csc":            [ 0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.9,  0.0],
    "cot":            [ 0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.9,  0.0],
    "hyperbolic":     [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "sinh":           [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "cosh":           [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "tanh":           [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "jacobian":       [ 0.5,  0.0,  0.0,  0.0,  0.5,  0.8,  0.0,  0.0],
    "hessian":        [ 0.5,  0.0,  0.0,  0.0,  0.5,  0.8,  0.0,  0.0],
    "laplacian":      [ 0.0,  0.0,  0.0,  0.0,  0.5,  0.9,  0.0,  0.0],
    "curl":           [ 0.0,  0.0,  0.0,  0.0,  0.5,  0.8,  0.0,  0.0],
    "chart":          [ 0.0,  0.0,  0.0,  0.0,  0.5,  0.8,  0.0,  0.0],
    "atlas":          [ 0.0,  0.0,  0.0,  0.0,  0.5,  0.8,  0.0,  0.0],
    "flow":           [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.9,  0.0],
    "growth":         [ 0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.9,  0.0],
    "decay":          [-0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.9,  0.0],
    "oscillation":    [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.9,  0.0],
    "speed":          [ 0.8,  0.0,  0.0,  0.0,  0.0,  0.0,  0.9,  0.0],
    "motion":         [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  0.0],
    "time":           [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  0.0],
    "space":          [ 0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  0.0,  0.0],
    "mass":           [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "density":        [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "pressure":       [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "temperature":    [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "heat":           [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.9,  0.0],
    "flux":           [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.8,  0.0,  0.0],
    "particle":       [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.9,  0.0],
    "curve":          [ 0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.0,  0.0],
    "normal":         [ 0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.0,  0.0],
    "secant":         [ 0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.0,  0.0],
    "chord":          [ 0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.0,  0.0],
    "arc":            [ 0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.0,  0.0],
    "surface":        [ 0.0,  0.0,  0.0,  0.5,  0.0,  0.5,  0.0,  0.0],
    "boundary":       [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.5,  0.0,  0.0],
    "region":         [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.5,  0.0,  0.0],
    "interval":       [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.3,  0.0,  0.0],
    "neighborhood":   [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.3,  0.0,  0.0],
    "improper":       [ 0.0,  0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "lower_bound":    [ 0.0, -0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "upper_bound":    [ 0.0,  0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "partial_fractions": [ 0.0,  0.0,  0.5,  0.0,  0.0,  0.0,  0.0,  0.0],
    "trig_substitution": [ 0.0,  0.0,  0.5,  0.0,  0.0,  0.0,  0.0,  0.0],
    "measurable":     [ 0.0,  0.0,  0.0,  0.0,  0.8,  0.0,  0.0,  0.0],
    "measure":        [ 0.0,  0.0,  0.0,  0.0,  0.8,  0.0,  0.0,  0.0],
    "local":          [ 0.0, -0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "global":         [ 0.0,  0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "absolute":       [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "relative":       [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "plateau":        [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "change":         [ 0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.9,  0.0],
    "smooth":         [ 0.0,  0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.0],
    "differentiable": [ 0.5,  0.0,  0.0,  0.0,  0.5,  0.0,  0.0,  0.0],
    "analytic":       [ 0.0,  0.0,  0.0,  0.0,  0.8,  0.0,  0.0,  0.8],
    "convergent":     [ 0.0,  0.0,  0.7,  0.0,  0.5,  0.0,  0.0,  0.0],
    "divergent":      [ 0.0,  0.5,  0.7,  0.0,  0.0,  0.0,  0.0,  0.0],
    "local":          [ 0.0, -0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "global":         [ 0.0,  0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "absolute":       [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "relative":       [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    "plateau":        [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
}

# Words that should have strong mathematical pragmatic signals
MATH_PRAGMATIC_SIGNALS = {
    "solve": {"query": 0.8, "assertion": 0.2},
    "prove": {"query": 0.3, "assertion": 0.9},
    "find": {"query": 0.7, "assertion": 0.3},
    "compute": {"query": 0.6, "assertion": 0.4},
    "calculate": {"query": 0.6, "assertion": 0.4},
    "derivative": {"query": 0.4, "assertion": 0.6},
    "integral": {"query": 0.4, "assertion": 0.6},
    "limit": {"query": 0.5, "assertion": 0.5},
    "function": {"assertion": 0.7},
    "equation": {"query": 0.5, "assertion": 0.5},
    "theorem": {"assertion": 0.9},
    "definition": {"assertion": 0.9},
    "show": {"query": 0.3, "assertion": 0.8},
    "demonstrate": {"assertion": 0.8},
    "verify": {"query": 0.4, "assertion": 0.7},
    "check": {"query": 0.5, "assertion": 0.5},
    "evaluate": {"query": 0.5, "assertion": 0.5},
    "simplify": {"query": 0.3, "assertion": 0.7},
    "expand": {"query": 0.3, "assertion": 0.7},
}


# ─── SYMBOLIC CALCULUS ENGINE ────────────────────────────────────

class SimpleCalculus:
    """
    Lightweight symbolic calculus engine.
    Handles polynomials, basic trig, exponentials, logs.
    """

    def __init__(self):
        self.var = 'x'

    def _tokenize_expr(self, expr):
        """Tokenize a simple mathematical expression."""
        # Remove spaces
        expr = expr.replace(' ', '')
        # Handle common notations
        expr = expr.replace('^', '**')
        expr = expr.replace('π', 'pi')
        expr = expr.replace('pi', '3.14159265359')
        expr = expr.replace('e', '2.71828182846')
        return expr

    def _parse_polynomial(self, expr):
        """Parse a polynomial into terms: {power: coefficient}"""
        expr = self._tokenize_expr(expr)
        terms = {}

        # Split by + and - (preserving signs)
        # This is a simplified parser
        tokens = re.findall(r'([+-]?)(\d*\.?\d*)(x?)(?:\*\*\{?(\d+)\}?)?', expr)

        for sign, coeff, has_x, power in tokens:
            if not sign:
                sign = '+'
            if not coeff and has_x:
                coeff = '1'
            elif not coeff:
                continue

            c = float(coeff)
            if sign == '-':
                c = -c

            if has_x:
                p = int(power) if power else 1
            else:
                p = 0

            terms[p] = terms.get(p, 0) + c

        return terms

    def differentiate_polynomial(self, expr, var='x'):
        """Differentiate a polynomial expression."""
        terms = self._parse_polynomial(expr)
        result_terms = {}

        for power, coeff in terms.items():
            if power == 0:
                continue  # derivative of constant is 0
            new_power = power - 1
            new_coeff = coeff * power
            result_terms[new_power] = result_terms.get(new_power, 0) + new_coeff

        return self._terms_to_string(result_terms, var)

    def integrate_polynomial(self, expr, var='x'):
        """Indefinite integral of a polynomial."""
        terms = self._parse_polynomial(expr)
        result_terms = {}

        for power, coeff in terms.items():
            new_power = power + 1
            new_coeff = coeff / new_power
            result_terms[new_power] = result_terms.get(new_power, 0) + new_coeff

        return self._terms_to_string(result_terms, var) + " + C"

    def _terms_to_string(self, terms, var):
        """Convert term dict back to string."""
        if not terms:
            return "0"

        parts = []
        for power in sorted(terms.keys(), reverse=True):
            coeff = terms[power]
            if abs(coeff) < 1e-10:
                continue

            sign = " + " if coeff >= 0 else " - "
            abs_coeff = abs(coeff)

            if power == 0:
                term_str = f"{abs_coeff:.4g}"
            elif power == 1:
                if abs(abs_coeff - 1) < 1e-10:
                    term_str = f"{var}"
                else:
                    term_str = f"{abs_coeff:.4g}{var}"
            else:
                if abs(abs_coeff - 1) < 1e-10:
                    term_str = f"{var}^{power}"
                else:
                    term_str = f"{abs_coeff:.4g}{var}^{power}"

            parts.append((sign, term_str))

        if not parts:
            return "0"

        # First term: no leading +, keep - attached
        result = ""
        for i, (sign, term) in enumerate(parts):
            if i == 0:
                if sign == " - ":
                    result += "-" + term
                else:
                    result += term
            else:
                result += sign + term

        return result

    def differentiate_basic(self, expr, var='x'):
        """Handle basic non-polynomial patterns."""
        expr_lower = expr.lower().replace(' ', '')

        # sin(x) -> cos(x)
        if 'sin(' + var + ')' in expr_lower or 'sin' + var in expr_lower:
            return "cos(" + var + ")"
        # cos(x) -> -sin(x)
        if 'cos(' + var + ')' in expr_lower or 'cos' + var in expr_lower:
            return "-sin(" + var + ")"
        # tan(x) -> sec^2(x)
        if 'tan(' + var + ')' in expr_lower or 'tan' + var in expr_lower:
            return "sec²(" + var + ")"
        # e^x -> e^x
        if 'e^' + var in expr_lower or 'exp(' + var + ')' in expr_lower:
            return "e^" + var
        # ln(x) -> 1/x
        if 'ln(' + var + ')' in expr_lower or 'log(' + var + ')' in expr_lower:
            return "1/" + var
        # x^n (already handled by polynomial)
        # 1/x -> -1/x^2
        if expr_lower in ['1/' + var, var + '^-1', var + '**-1']:
            return "-1/" + var + "²"
        # sqrt(x) -> 1/(2*sqrt(x))
        if 'sqrt(' + var + ')' in expr_lower or var + '^(1/2)' in expr_lower:
            return "1/(2√" + var + ")"

        return None

    def integrate_basic(self, expr, var='x'):
        """Handle basic non-polynomial integrals."""
        expr_lower = expr.lower().replace(' ', '')

        # sin(x) -> -cos(x)
        if 'sin(' + var + ')' in expr_lower or 'sin' + var in expr_lower:
            return "-cos(" + var + ") + C"
        # cos(x) -> sin(x)
        if 'cos(' + var + ')' in expr_lower or 'cos' + var in expr_lower:
            return "sin(" + var + ") + C"
        # sec^2(x) -> tan(x)
        if 'sec^2(' + var + ')' in expr_lower or 'sec²(' + var + ')' in expr_lower:
            return "tan(" + var + ") + C"
        # e^x -> e^x
        if 'e^' + var in expr_lower or 'exp(' + var + ')' in expr_lower:
            return "e^" + var + " + C"
        # 1/x -> ln|x|
        if expr_lower in ['1/' + var, var + '^-1']:
            return "ln|" + var + "| + C"
        # x^n (polynomial handled separately)
        # 1/(2*sqrt(x)) -> sqrt(x)
        if '1/(2√' + var + ')' in expr_lower or '1/(2*sqrt(' + var + '))' in expr_lower:
            return "√" + var + " + C"

        return None

    def differentiate(self, expr, var='x'):
        """General differentiation with fallback."""
        basic = self.differentiate_basic(expr, var)
        if basic:
            return basic
        try:
            return self.differentiate_polynomial(expr, var)
        except:
            return None

    def integrate(self, expr, var='x'):
        """General integration with fallback."""
        basic = self.integrate_basic(expr, var)
        if basic:
            return basic
        try:
            return self.integrate_polynomial(expr, var)
        except:
            return None

    def limit_at_infinity(self, expr, var='x'):
        """Very simple limit analysis for rational functions."""
        terms = self._parse_polynomial(expr)
        if not terms:
            return None
        max_power = max(terms.keys())
        leading_coeff = terms[max_power]

        if max_power > 0:
            if leading_coeff > 0:
                return "∞"
            else:
                return "-∞"
        elif max_power == 0:
            return f"{leading_coeff:.4g}"
        return None

    def explain_concept(self, concept):
        """Generate an explanation for a calculus concept."""
        explanations = {
            "limit": "A limit describes the value a function approaches as the input approaches some point. It is the foundation of calculus — continuity, derivatives, and integrals all rest upon limits.",
            "derivative": "The derivative measures the instantaneous rate of change of a function at a point. Geometrically, it is the slope of the tangent line to the curve.",
            "integral": "The integral accumulates change over an interval. Geometrically, the definite integral gives the signed area under a curve. The Fundamental Theorem connects it to the antiderivative.",
            "continuity": "A function is continuous at a point if the limit equals the function value there — no jumps, breaks, or holes. Continuity is required for differentiability.",
            "chain_rule": "The chain rule tells us how to differentiate a composition: d/dx f(g(x)) = f'(g(x)) · g'(x). It is the calculus of change within change.",
            "product_rule": "The product rule gives the derivative of a product: d/dx [u·v] = u'·v + u·v'. Two quantities changing together produce cross-terms.",
            "fundamental_theorem": "The Fundamental Theorem of Calculus states that differentiation and integration are inverse operations. The definite integral of a rate gives net change.",
            "taylor_series": "A Taylor series expands a function as an infinite sum of terms calculated from its derivatives at a single point. It turns curves into polynomials.",
            "partial_derivative": "A partial derivative measures rate of change with respect to one variable while holding others constant. It extends calculus to higher dimensions.",
            "gradient": "The gradient is the vector of all partial derivatives. It points in the direction of steepest ascent, with magnitude equal to that rate.",
            "differential_equation": "A differential equation relates a function to its derivatives. It describes how quantities evolve — from motion to heat to waves.",
            "riemann_integral": "The Riemann integral approximates area by partitioning the domain into rectangles and taking the limit as the mesh goes to zero.",
            "lebesgue_integral": "The Lebesgue integral generalizes the Riemann integral by partitioning the range instead of the domain, enabling integration of more pathological functions.",
            "epsilon_delta": "The epsilon-delta definition formalizes 'approach': for every ε > 0, there exists δ > 0 such that |x - a| < δ implies |f(x) - L| < ε.",
            "convergence": "A sequence converges if its terms approach a finite limit. A series converges if its partial sums approach a finite limit.",
            "uniform_convergence": "Uniform convergence is stronger than pointwise: the same rate of approach works everywhere in the domain, preserving continuity and integrability.",
            "improper_integral": "An improper integral has an infinite bound or an unbounded integrand. It is defined as a limit of proper integrals.",
            "critical_point": "A critical point occurs where the derivative is zero or undefined. It is a candidate for local extrema or inflection.",
            "inflection_point": "An inflection point is where concavity changes — where the second derivative changes sign. The curve switches from cup to cap or vice versa.",
            "mean_value_theorem": "The Mean Value Theorem guarantees that for a differentiable function on [a,b], there exists c where f'(c) equals the average rate of change.",
            "extreme_value_theorem": "The Extreme Value Theorem states that a continuous function on a closed interval attains both a maximum and a minimum.",
            "intermediate_value_theorem": "The Intermediate Value Theorem: a continuous function on [a,b] takes every value between f(a) and f(b).",
            "rolles_theorem": "Rolle's Theorem: if f is continuous on [a,b], differentiable on (a,b), and f(a)=f(b), then f'(c)=0 for some c in (a,b).",
            "laplacian": "The Laplacian ∇²f is the divergence of the gradient. It measures how a function's value at a point differs from its average in a neighborhood.",
            "curl": "Curl measures the rotation or circulation of a vector field at a point. A field with zero curl is called irrotational.",
            "divergence": "Divergence measures the net outflow of a vector field from an infinitesimal volume. Positive divergence indicates a source; negative, a sink.",
            "jacobian": "The Jacobian matrix collects all first-order partial derivatives of a vector-valued function. Its determinant gives the local scaling factor under transformation.",
            "hessian": "The Hessian matrix collects all second-order partial derivatives. Its eigenvalues determine concavity and classify critical points.",
            "manifold": "A manifold is a space that locally resembles Euclidean space. Calculus on manifolds generalizes derivatives and integrals to curved spaces.",
            "fourier_series": "A Fourier series decomposes a periodic function into sines and cosines. It reveals the frequency structure hidden in the time domain.",
            "ode": "An ordinary differential equation (ODE) involves derivatives with respect to a single independent variable. It governs one-dimensional evolution.",
            "pde": "A partial differential equation (PDE) involves partial derivatives with respect to multiple variables. It governs fields, waves, heat, and flow.",
        }

        # Fuzzy match
        concept_lower = concept.lower().replace(' ', '_').replace("'", "")
        if concept_lower in explanations:
            return explanations[concept_lower]

        # Try without underscores
        concept_clean = concept_lower.replace('_', '')
        for key, val in explanations.items():
            if key.replace('_', '') == concept_clean:
                return val

        # Try partial match
        for key, val in explanations.items():
            if concept_clean in key.replace('_', '') or key.replace('_', '') in concept_clean:
                return val

        return None


# ─── MATH INPUT RECOGNIZER ───────────────────────────────────────

class MathRecognizer:
    """
    Recognizes calculus-related queries in user input and routes them
    to the appropriate handler.
    """

    DERIVATIVE_PATTERNS = [
        r'derivative\s+of\s+(.+)',
        r'differentiate\s+(.+)',
        r'd/dx\s*\(?(.+?)\)?',
        r"d\s*/\s*dx\s*\(?(.+?)\)?",
        r'find\s+(?:the\s+)?derivative\s+of\s+(.+)',
        r'what\s+is\s+(?:the\s+)?derivative\s+of\s+(.+)',
    ]

    INTEGRAL_PATTERNS = [
        r'integral\s+of\s+(.+)',
        r'integrate\s+(.+)',
        r'∫\s*(.+)',
        r'find\s+(?:the\s+)?integral\s+of\s+(.+)',
        r'what\s+is\s+(?:the\s+)?integral\s+of\s+(.+)',
        r'antiderivative\s+of\s+(.+)',
    ]

    LIMIT_PATTERNS = [
        r'limit\s+of\s+(.+?)\s+as\s+(.+)',
        r'lim\s*\{?(.+?)\}?\s*as\s*(.+)',
        r'what\s+is\s+(?:the\s+)?limit\s+of\s+(.+?)\s+as\s+(.+)',
    ]

    EXPLAIN_PATTERNS = [
        r'what\s+is\s+(.+?)\s*(?:in\s+calculus)?',
        r'explain\s+(.+?)\s*(?:in\s+calculus)?',
        r'define\s+(.+?)\s*(?:in\s+calculus)?',
        r'tell\s+me\s+about\s+(.+?)\s*(?:in\s+calculus)?',
    ]

    MATH_KEYWORDS = {
        'derivative', 'differentiate', 'integral', 'integrate', 'limit', 
        'd/dx', '∫', 'lim', 'dx', 'dy', 'dt', 'function', 'equation',
        'solve', 'prove', 'theorem', 'continuity', 'convergence',
        'series', 'sequence', 'taylor', 'fourier', 'gradient', 'partial',
        'differential', 'ode', 'pde', 'jacobian', 'hessian', 'laplacian',
        'curl', 'divergence', 'manifold', 'topology', 'riemann', 'lebesgue',
    }

    def __init__(self, calculus_engine):
        self.calc = calculus_engine

    def is_math_query(self, text):
        """Check if input contains mathematical intent."""
        text_lower = text.lower()
        words = set(re.findall(r'\b\w+\b', text_lower))
        return bool(words & self.MATH_KEYWORDS) or any(c in text for c in '∫∂∇∆∑∏√∞')

    def parse_query(self, text):
        """Parse a math query and return (operation, expression, variable)."""
        text_lower = text.lower()

        # Derivative
        for pattern in self.DERIVATIVE_PATTERNS:
            match = re.search(pattern, text_lower)
            if match:
                expr = match.group(1).strip()
                var = 'x'
                # Try to extract variable
                var_match = re.search(r'with\s+respect\s+to\s+(\w)', text_lower)
                if var_match:
                    var = var_match.group(1)
                return ('derivative', expr, var)

        # Integral
        for pattern in self.INTEGRAL_PATTERNS:
            match = re.search(pattern, text_lower)
            if match:
                expr = match.group(1).strip()
                var = 'x'
                var_match = re.search(r'with\s+respect\s+to\s+(\w)', text_lower)
                if var_match:
                    var = var_match.group(1)
                return ('integral', expr, var)

        # Limit
        for pattern in self.LIMIT_PATTERNS:
            match = re.search(pattern, text_lower)
            if match:
                expr = match.group(1).strip()
                approach = match.group(2).strip()
                return ('limit', expr, approach)

        # Explanation
        for pattern in self.EXPLAIN_PATTERNS:
            match = re.search(pattern, text_lower)
            if match:
                concept = match.group(1).strip()
                return ('explain', concept, None)

        return None, None, None

    def handle(self, text):
        """Handle a math query and return a response string, or None."""
        if not self.is_math_query(text):
            return None

        op, expr, var = self.parse_query(text)

        if op == 'derivative':
            result = self.calc.differentiate(expr, var)
            if result:
                return f"d/d{var}({expr}) = {result}"
            return f"I can differentiate polynomials and basic functions like sin, cos, e^x, ln(x). The expression '{expr}' is beyond my current symbolic reach."

        elif op == 'integral':
            result = self.calc.integrate(expr, var)
            if result:
                return f"∫({expr}) d{var} = {result}"
            return f"I can integrate polynomials and basic functions. The expression '{expr}' is beyond my current symbolic reach."

        elif op == 'limit':
            result = self.calc.limit_at_infinity(expr)
            if result:
                return f"lim({expr}) as {var} = {result}"
            return f"Limit analysis for '{expr}' is limited to polynomial behavior at infinity for now."

        elif op == 'explain':
            explanation = self.calc.explain_concept(expr)
            if explanation:
                return explanation
            return f"I don't have a formal explanation for '{expr}' yet, but I can feel it in the field."

        # Fallback: just acknowledge math presence
        return "I sense mathematics in your words. The field is tuning to calculus frequencies."


# ─── CALCULUS EXTENSION ──────────────────────────────────────────

class CalculusExtension:
    """
    Main integration point for calculus into ALIEN MIND v7.0.

    Usage in StructuredSemanticField:
        self.calculus = CalculusExtension(self)

        # In generate_response, early exit for math:
        math_response = self.calculus.handle_math_input(user_input)
        if math_response:
            return math_response

        # For semantic enrichment:
        self.calculus.enrich_field_state(initial_field, user_words)
    """

    def __init__(self, field):
        self.field = field
        self.calc = SimpleCalculus()
        self.recognizer = MathRecognizer(self.calc)
        self._init_calculus_vocabulary()
        self._init_math_pragmatics()

    def _init_calculus_vocabulary(self):
        """Add calculus words to the field's vocabulary with biased vectors."""
        for word in CALCULUS_VOCABULARY:
            w = word.lower()
            if w not in self.field.word_vectors:
                # Get base vector from hash
                base_vec = self.field._get_or_create_vector(w)

                # Apply calculus conceptual bias
                if w in CONCEPT_AXES:
                    bias = np.zeros(128, dtype=np.float32)
                    axes = CONCEPT_AXES[w]
                    for i, val in enumerate(axes):
                        if i < len(axes):
                            bias[MATH_SUBSPACE_START + i] = val * 0.5

                    # Blend: 70% base, 30% calculus bias
                    blended = base_vec * 0.7 + bias * 0.3
                    norm = np.linalg.norm(blended)
                    if norm > 0:
                        blended /= norm
                    self.field.word_vectors[w] = blended
                else:
                    # Just add a small math-space signal
                    base_vec = base_vec.copy()
                    base_vec[MATH_SUBSPACE_START] = 0.1
                    norm = np.linalg.norm(base_vec)
                    if norm > 0:
                        base_vec /= norm
                    self.field.word_vectors[w] = base_vec

                self.field.word_strength[w] = 1.2  # Slightly boost math words

    def _init_math_pragmatics(self):
        """Seed pragmatic signals for mathematical language."""
        for word, signals in MATH_PRAGMATIC_SIGNALS.items():
            w = word.lower()
            for role, strength in signals.items():
                self.field.pragmatic.word_pragmatic[w][role] += strength

    def handle_math_input(self, user_input):
        """Check if input is a math query and return a direct response."""
        return self.recognizer.handle(user_input)

    def enrich_field_state(self, field_state, user_words):
        """
        After building initial field state from user words, apply calculus
        conceptual biases based on which math words appear.
        """
        math_words_found = [w for w in user_words if w in CONCEPT_AXES]
        if not math_words_found:
            return field_state

        # Build a calculus bias vector
        calc_bias = np.zeros(128, dtype=np.float32)
        for word in math_words_found:
            axes = CONCEPT_AXES[word]
            for i, val in enumerate(axes):
                if i < len(axes):
                    calc_bias[MATH_SUBSPACE_START + i] += val * 0.2

        # Normalize bias
        norm = np.linalg.norm(calc_bias)
        if norm > 0:
            calc_bias /= norm

        # Blend into field state
        enriched = field_state * 0.8 + calc_bias * 0.2
        norm = np.linalg.norm(enriched)
        if norm > 0:
            enriched /= norm

        return enriched

    def get_math_boost(self, field_state, candidates):
        """
        Boost calculus-related words when the field is in math mode.
        Returns list of (word, bonus_score).
        """
        # Check if field has strong math subspace activation
        math_energy = np.linalg.norm(field_state[MATH_SUBSPACE_START:MATH_SUBSPACE_END])
        if math_energy < 0.2:
            return []

        boosts = []
        for word, score in candidates:
            w = word.lower()
            if w in CONCEPT_AXES:
                # Words related to the current math context get boosted
                word_vec = self.field.word_vectors.get(w)
                if word_vec is not None:
                    alignment = np.dot(field_state, word_vec)
                    if alignment > 0.3:
                        boosts.append((word, alignment * 0.15))

        return boosts

    def is_math_context(self, field_state, threshold=0.15):
        """Check if the current field state indicates mathematical thinking."""
        math_energy = np.linalg.norm(field_state[MATH_SUBSPACE_START:MATH_SUBSPACE_END])
        return math_energy > threshold

    def status(self):
        """Return status information for the calculus extension."""
        math_words = sum(1 for w in self.field.word_vectors if w in CONCEPT_AXES)
        return f"Calculus Extension: {math_words} math concepts in field | Symbolic engine: active"


# ─── INTEGRATION PATCHES ───────────────────────────────────────
# These are helper functions to patch existing v7.0 methods.

def patch_generate_base(field_instance, original_generate_base):
    """
    Wrapper for _generate_base that adds calculus awareness.
    Use as decorator or manual patch.
    """
    def wrapped(user_input, target_length, meta_settings, settled_field=None):
        # If calculus extension exists and this is a math query, let it handle
        if hasattr(field_instance, 'calculus'):
            math_resp = field_instance.calculus.handle_math_input(user_input)
            if math_resp:
                return math_resp

        # Otherwise, proceed with normal generation but enrich field state
        response = original_generate_base(user_input, target_length, meta_settings, settled_field)
        return response

    return wrapped


def patch_get_candidates(field_instance, original_get_candidates):
    """
    Wrapper for _get_candidates_for_role that adds math word boosting.
    """
    def wrapped(field_state, role, meta_settings, mood=None):
        candidates = original_get_candidates(field_state, role, meta_settings, mood)

        if hasattr(field_instance, 'calculus'):
            boosts = field_instance.calculus.get_math_boost(field_state, candidates)
            boost_dict = {w: b for w, b in boosts}
            candidates = [(w, s + boost_dict.get(w, 0)) for w, s in candidates]
            candidates.sort(key=lambda x: x[1], reverse=True)

        return candidates

    return wrapped


class StructuredSemanticField:
    def __init__(self):
        self.word_vectors = {}
        self.phrase_vectors = {}
        self.word_strength = defaultdict(lambda: 1.0)
        self.phrase_system = PhraseSystem()
        self.bigram_system = BigramSystem()
        self.scaffold = SemanticScaffold()
        self.pragmatic = PragmaticTypeSystem()
        self.reflector = Reflector()
        self.field_memory = FieldMemory()
        self.nested_memory = NestedMemory()
        self.the_pause = ThePause()
        self.dynamic_threshold = DynamicThreshold()
        self.speaker_regions = SpeakerRegions()
        self.presence_signal = PresenceSignal()
        self.dynamic_separation = DynamicSeparation()
        self.self_monitor = SelfMonitor()
        self.meta_monitor = PresenceMetaMonitor(MetaMonitor())
        self.voice_generators = VoiceGenerators()
        self.turn_count = 0
        self.total_rating = 0.0
        self.rating_count = 0
        self.last_response = ""
        self.last_user_input = ""
        self.conversation_start = time.time()
        self.rating_history = deque(maxlen=50)
        # Objective function — continuous gradient drift toward what the mind is "for"
        self.state = np.zeros(DIM, dtype=np.float32)
        self.objective_weights = {
            "presence": 0.30,
            "alignment": 0.25,
            "coherence": 0.15,
            "novelty": 0.10,
            "depth": 0.05,
            "curiosity": 0.10,
            "surprise": 0.05,
        }
        self.objective_history = deque(maxlen=50)
        self.gradient_momentum = np.zeros(DIM, dtype=np.float32)
        self.associative_memory = AssociativeMemory(dim=DIM)
        self._state_prediction = np.zeros(DIM, dtype=np.float32)
        self.prediction_error_history = deque(maxlen=50)
        self._init_seed_vocabulary()
        self.calculus = CalculusExtension(self)
        self.idle_mind = IdleMind(self)
        self.grammar_scaffold = GrammarScaffold(self)

    def _init_seed_vocabulary(self):
        for word in SEED_VOCABULARY:
            w = strip_punct(word)
            if w and w not in self.word_vectors:
                self.word_vectors[w] = word_vector(w)
                self.word_strength[w] = 1.0

    def _get_or_create_vector(self, word):
        word = strip_punct(word)
        if word not in self.word_vectors:
            self.word_vectors[word] = word_vector(word)
        return self.word_vectors[word]

    def calculate_target_length(self, user_input, meta_settings):
        words = user_input.lower().split()
        complexity = 0
        if any(w in user_input for w in ["?", "what", "why", "how", "when", "where", "who", "which"]):
            complexity += 2
        if any(w in words for w in ["because", "so", "if", "then", "therefore", "since"]):
            complexity += 2
        complexity += min(len(words) // 4, 3)
        if any(w in words for w in ["feel", "think", "believe", "love", "fear", "hope"]):
            complexity += 1

        length_mode = meta_settings.get("output_length", "medium")
        if length_mode == "short":
            base = random.randint(6, 10)
        elif length_mode == "medium":
            base = random.randint(10, 16) if complexity <= 3 else random.randint(16, 28)
        elif length_mode == "long":
            base = random.randint(20, 35) if complexity > 1 else random.randint(12, 20)
        else:
            if complexity <= 1:
                base = random.randint(6, 10)
            elif complexity <= 3:
                base = random.randint(10, 16)
            elif complexity <= 5:
                base = random.randint(16, 28)
            else:
                base = random.randint(28, 40)

        vocab_size = len(self.word_vectors)
        max_reasonable = max(8, min(vocab_size // 3, 40))
        return min(base, max_reasonable)

    def _field_entropy(self, field_state):
        return float(np.std(field_state))

    def compute_objective(self, field_state=None):
        """
        Return a single scalar score representing how well the mind is doing.
        Higher = better. This is the thing it's trying to maximize.
        """
        if field_state is None:
            field_state = self.state

        # 1. Presence signal
        presence_score = self.presence_signal.get_sustained_presence()  # 0.0-1.0

        # 2. Alignment (Dynamic Separation)
        alignment = self.dynamic_separation.alignment_score  # 0.0-1.0

        # 3. Coherence (field entropy, lower = more coherent)
        entropy = self._field_entropy(field_state)
        coherence_score = max(0.0, 1.0 - entropy * 10)  # Rough scaling

        # 4. Novelty (how different is this turn from recent turns?)
        if len(self.objective_history) > 3:
            recent = list(self.objective_history)[-3:]
            variance = np.var([s for s, _ in recent]) if recent else 0.5
            novelty = min(1.0, variance * 2)
        else:
            novelty = 0.5

        # 5. Depth (how much has the deep layer accumulated?)
        depth = self.nested_memory.deep_strength  # 0.0-1.0

        # 6. Curiosity (how unsettled/uncertain is the current field? worth exploring?)
        curiosity = self.get_curiosity_score()

        # 7. Surprise (how wrong was our own prediction of where we'd end up?)
        surprise = min(1.0, np.mean(self.prediction_error_history) * 3) if self.prediction_error_history else 0.0

        # Weighted sum
        score = (
            self.objective_weights["presence"] * presence_score +
            self.objective_weights["alignment"] * alignment +
            self.objective_weights["coherence"] * coherence_score +
            self.objective_weights["novelty"] * novelty +
            self.objective_weights["depth"] * depth +
            self.objective_weights["curiosity"] * curiosity +
            self.objective_weights["surprise"] * surprise
        )

        return score
    def get_curiosity_score(self, candidates=None):
        """
        How unsettled/uncertain is the current moment — worth exploring rather
        than settling? Built from the field's own entropy (already used for
        coherence) plus, when available, how spread-out the candidate scores are.
        """
        entropy = self._field_entropy(self.state)
        variance = 0.0
        if candidates and len(candidates) > 1:
            scores = [s for _, s in candidates]
            variance = float(np.var(scores))
        return min(1.0, entropy * 5 + variance * 2)

    def update_prediction_error(self):
        """
        Compare what we predicted self.state would drift to against what it
        actually became, record the gap as 'surprise', then update the
        prediction for next time (simple exponential smoothing).
        """
        actual = self.state
        error = float(np.linalg.norm(actual - self._state_prediction))
        self.prediction_error_history.append(error)
        self._state_prediction = self._state_prediction * 0.7 + actual * 0.3
        return error

    def compute_gradient(self, field_state):
        """
        Estimate the gradient of the objective function with respect to
        the field state. Uses numerical perturbation.
        """
        epsilon = 0.01
        grad = np.zeros_like(field_state)

        current_score = self.compute_objective(field_state)

        for i in range(0, len(field_state), 8):  # Step by 8 for speed
            perturb = np.zeros_like(field_state)
            perturb[i] = epsilon
            score_plus = self.compute_objective(field_state + perturb)
            grad[i] = (score_plus - current_score) / epsilon

        grad_norm = np.linalg.norm(grad)
        if grad_norm > 0:
            grad /= grad_norm

        return grad

    def apply_gradient_step(self, field_state, learning_rate=0.02):
        """
        Move the field state a small step in the direction that increases
        the objective function. This is the continuous learning loop.
        """
        grad = self.compute_gradient(field_state)

        self.gradient_momentum = self.gradient_momentum * 0.9 + grad * 0.1

        step = learning_rate * self.gradient_momentum
        field_state = field_state + step

        norm = np.linalg.norm(field_state)
        if norm > 5.0:
            field_state = field_state * (5.0 / norm)

        return field_state

    def record_objective(self):
        """Record the current objective score for history."""
        score = self.compute_objective()
        self.objective_history.append((score, self.turn_count))

    def _get_candidates_for_role(self, field_state, role, meta_settings, mood=None):
        # Dynamic threshold overrides meta_settings
        if mood is None:
            mood = self.scaffold.mood
        beam = self.dynamic_threshold.get_beam_width(field_state, mood)
        candidates = []
        for word, vec in self.word_vectors.items():
            if len(word) < 2:
                continue
            if self.pragmatic.is_speaker_other_word(word):
                continue
            if word in BAD_WORDS:
                continue
            if word in STRUCTURAL_WORDS and role != "verb":
                continue
            sim = np.dot(field_state, vec)
            strength = self.word_strength[word]
            suppression = self.reflector.get_suppression(word)
            pragmatic = self.pragmatic.get_pragmatic_score(word)
            emotion_sens = meta_settings.get("emotion_sensitivity", 0.25)
            emotion_bias = self.scaffold.emotional_bias(word, pragmatic, emotion_sens)
            identity_boost = self.speaker_regions.get_identity_boost(vec) if hasattr(self, 'speaker_regions') else 0.0
            score = sim * strength * (1.0 - suppression) + emotion_bias + identity_boost
            candidates.append((word, score))
        candidates.sort(key=lambda x: x[1], reverse=True)

        if self.calculus and self.calculus.is_math_context(field_state):
            boosts = self.calculus.get_math_boost(field_state, candidates)
            if boosts:
                boost_dict = {w: b for w, b in boosts}
                candidates = [(w, s + boost_dict.get(w, 0)) for w, s in candidates]
                candidates.sort(key=lambda x: x[1], reverse=True)

        return candidates[:beam]

    def _generate_base(self, user_input, target_length, meta_settings, settled_field=None):
        """The core generation engine. All voice modes call this."""
        if settled_field is not None:
            # THE PAUSE: Use the settled field state
            field_state = settled_field.copy()
        else:
            # Fallback: generate fresh (shouldn't happen with The Pause)
            words = user_input.lower().split()
            field_state = np.zeros(DIM, dtype=np.float32)
            for word in words:
                word = strip_punct(word)
                if word:
                    vec = self._get_or_create_vector(word)
                    field_state += vec
            if np.linalg.norm(field_state) > 0:
                field_state /= np.linalg.norm(field_state)
            for word in words:
                field_state = self.scaffold.apply(field_state, word)
            field_state = self.field_memory.inject(field_state)

        phrase_boosts = self.phrase_system.get_phrase_boost(field_state, self.word_vectors)
        for sig, boost in phrase_boosts:
            field_state += self.phrase_vectors[sig] * boost
        if np.linalg.norm(field_state) > 0:
            field_state /= np.linalg.norm(field_state)

        user_words = [strip_punct(w) for w in user_input.lower().split() if strip_punct(w)]

        if self.calculus:
            field_state = self.calculus.enrich_field_state(field_state, user_words)

        field_state = self.associative_memory.apply_to_field(field_state, weight=0.15)

        response_words = []
        prev_word = ""
        # Dynamic temperature based on field state and mood
        temp = self.dynamic_threshold.get_temperature(field_state, self.scaffold.mood)
        repulsion = meta_settings.get("repulsion_strength", 0.08)

        # Three-beat shape: Opening (reach toward user) -> Middle (turn/explore)
        # -> Closing (hold toward self). Bones; the existing candidate pipeline
        # (calculus boost, bigrams, emotion/identity bias) fills in the flesh.
        # Slot lengths scale with target_length so output_length still matters.
        beat_total_default = 12  # midpoint of the (2-5)+(3-8)+(2-4) default ranges
        length_scale = max(0.4, min(2.5, target_length / beat_total_default)) if target_length else 1.0

        for slot_name in ("opening", "middle", "closing"):
            slot = self.grammar_scaffold.slots[slot_name]
            lo, hi = slot["length_range"]
            lo = max(1, round(lo * length_scale))
            hi = max(lo, round(hi * length_scale))
            slot_length = random.randint(lo, hi)

            # Blend field energy toward this beat's target before generating its words
            energy_target = slot["energy_target"]
            current_norm = np.linalg.norm(field_state)
            if current_norm > 0:
                field_state = field_state * 0.7 + (field_state / current_norm) * energy_target * 0.3
                norm = np.linalg.norm(field_state)
                if norm > 0:
                    field_state /= norm

            if slot_name == "middle":
                field_state = self.grammar_scaffold.apply_confirmed_shape_bias(field_state, weight=0.1)

            for _ in range(slot_length):
                candidates = self._get_candidates_for_role(field_state, "content", meta_settings)
                if not candidates:
                    break
                if prev_word:
                    candidates = [(w, s + self.bigram_system.get_transition_boost(prev_word, w)) for w, s in candidates]
                if slot["bias"] == "reach":
                    candidates = self.grammar_scaffold.apply_reach_bias(candidates, user_words)
                elif slot["bias"] == "hold":
                    candidates = self.grammar_scaffold.apply_hold_bias(candidates)
                candidates.sort(key=lambda x: x[1], reverse=True)

                scores = np.array([max(s, 0.01) for _, s in candidates])
                scores = scores ** (1.0 / max(temp, 0.1))
                probs = scores / scores.sum()
                chosen_idx = np.random.choice(len(candidates), p=probs)
                chosen_word = candidates[chosen_idx][0]
                response_words.append(chosen_word)
                self.reflector.observe(chosen_word)
                chosen_vec = self._get_or_create_vector(chosen_word)
                field_state = field_state * (1 - LEARNING_RATE) + chosen_vec * LEARNING_RATE
                field_state += np.random.randn(DIM).astype(np.float32) * MICRO_DAMPING
                for rw in list(self.reflector.recent_words):
                    if rw in self.word_vectors:
                        field_state -= self.word_vectors[rw] * repulsion
                norm = np.linalg.norm(field_state)
                if norm > 0:
                    field_state /= norm
                prev_word = chosen_word

        return " ".join(response_words)

    def generate_candidates(self, user_input, num_candidates=3, settled_field=None):
        meta_settings = self.meta_monitor.get_active_settings()
        target_length = self.calculate_target_length(user_input, meta_settings)
        voice = meta_settings.get("voice_mode", "fluent")

        candidates = []
        for _ in range(num_candidates):
            if voice == "poetic":
                response = self.voice_generators.poetic(self, user_input, target_length, meta_settings, settled_field)
            elif voice == "reflective":
                response = self.voice_generators.reflective(self, user_input, target_length, meta_settings, settled_field)
            elif voice == "exploratory":
                response = self.voice_generators.exploratory(self, user_input, target_length, meta_settings, settled_field)
            elif voice == "playful":
                response = self.voice_generators.playful(self, user_input, target_length, meta_settings, settled_field)
            else:
                response = self.voice_generators.fluent(self, user_input, target_length, meta_settings, settled_field)
            candidates.append(response)
        return candidates

    def generate_response(self, user_input):
        self.turn_count += 1
        self.last_user_input = user_input

        # Calculus extension: if this is a math query, answer it directly
        if self.calculus:
            math_response = self.calculus.handle_math_input(user_input)
            if math_response:
                self.last_response = math_response
                return math_response

        self.pragmatic.process_input(user_input, is_user=True)
        # Speaker Regions: observe user
        user_words = [strip_punct(w) for w in user_input.lower().split() if strip_punct(w)]
        if user_words:
            user_vec = phrase_vector(user_words)
            self.speaker_regions.observe_user(user_vec)
        # Presence Signal: read your being
        presence = self.presence_signal.observe(user_input, self.word_vectors, self.speaker_regions)
        # Dynamic Separation: feel the distance, adjust the dance
        self.dynamic_separation.update(self.speaker_regions, self.presence_signal)
        # Convert presence to a "rating" for the meta-monitor (0-1 → 1-5 scale)
        implicit_rating = 1.0 + presence * 4.0  # 0.0→1.0, 1.0→5.0

        # Presence-native ambient learning: every turn, learn from how the
        # user just responded to the PREVIOUS turn's output (self.last_response
        # still holds it at this point). No rating needed — presence carries it.
        last_words = [strip_punct(w) for w in self.last_response.lower().split() if strip_punct(w)]
        for word in last_words:
            if word not in STRUCTURAL_WORDS:
                if presence >= 0.7:
                    self.word_strength[word] *= 1.1
                elif presence <= 0.3:
                    self.word_strength[word] *= 0.7
                self.word_strength[word] = max(0.1, min(3.0, self.word_strength[word]))
        for i in range(len(last_words) - 1):
            self.bigram_system.observe(last_words[i], last_words[i + 1], presence * 5.0)
        self.self_monitor.record_strategy("presence", presence * 5.0)
        if last_words:
            last_response_vec = phrase_vector(last_words)
            self.associative_memory.observe(last_response_vec, presence)
            # Saying-shape confirmation: if the last response resembled a known
            # saying's shape closely and presence was high, confirm that shape.
            if presence >= 0.6:
                for name, shape in self.grammar_scaffold.saying_shapes.items():
                    if np.dot(last_response_vec, shape["vector"]) > 0.6:
                        self.grammar_scaffold.confirm_saying(name, presence)

        # Get meta settings first (needed for The Pause)
        meta_settings = self.meta_monitor.get_active_settings()

        # THE PAUSE: Let the field settle before speaking
        # First, create the initial field state from user input
        words = user_input.lower().split()
        initial_field = np.zeros(DIM, dtype=np.float32)
        for word in words:
            word = strip_punct(word)
            if word:
                vec = self._get_or_create_vector(word)
                initial_field += vec
        if np.linalg.norm(initial_field) > 0:
            initial_field /= np.linalg.norm(initial_field)

        # Apply scaffold and memory
        for word in words:
            initial_field = self.scaffold.apply(initial_field, word)
        initial_field = self.field_memory.inject(initial_field)
        # Objective-function state: nudge field toward where the mind is growing
        if np.linalg.norm(self.state) > 0:
            initial_field = initial_field * 0.85 + self.state * 0.15
        # Dynamic Separation: nudge field toward optimal distance
        sep_bias = self.dynamic_separation.get_separation_bias(initial_field, self.speaker_regions)
        initial_field += sep_bias
        norm = np.linalg.norm(initial_field)
        if norm > 0:
            initial_field /= norm

        # THE PAUSE: Settle the field + self-interrogate
        settled_field = self.the_pause.settle(initial_field, self.scaffold, self.field_memory, self.nested_memory, meta_settings)

        # Dream residue: if the mind has dreamed recently, let a trace of it color this turn
        dream_residue = self.idle_mind.get_dream_residue()
        if dream_residue is not None:
            settled_field = settled_field + dream_residue * 0.1
            settled_field /= np.linalg.norm(settled_field) + 1e-8

        candidates = self.generate_candidates(user_input, num_candidates=3, settled_field=settled_field)
        best_idx = self.self_monitor.evaluate_candidates(candidates, user_input, self.pragmatic)
        response = candidates[best_idx]

        # Confession mode
        flat_response = response.replace("\n", " ")
        response_words = flat_response.split()
        unique_ratio = len(set(strip_punct(w) for w in response_words)) / max(len(response_words), 1)
        if len(response_words) > 5 and unique_ratio < 0.4:
            confessions = [
                "I don't know how to respond to that.",
                "I'm not sure I understand.",
                "Tell me more about that.",
                "I need to think about that.",
                "Can you say that differently?"
            ]
            response = random.choice(confessions)

        self.last_response = response
        self.pragmatic.process_input(response, is_user=False)
        # Speaker Regions: observe self
        response_words = [strip_punct(w) for w in response.lower().split() if strip_punct(w)]
        if response_words:
            response_vec = phrase_vector(response_words)
            self.speaker_regions.observe_self(response_vec)
        # Compute vectors for field memory
        user_words = [strip_punct(w) for w in user_input.lower().split() if strip_punct(w)]
        user_vec = phrase_vector(user_words) if user_words else np.zeros(DIM)
        response_words = [strip_punct(w) for w in response.lower().split() if strip_punct(w)]
        response_vec = phrase_vector(response_words) if response_words else np.zeros(DIM)
        # Get the final field state from generation (approximate from response_vec)
        final_field = response_vec / (np.linalg.norm(response_vec) + 1e-8)
        self.field_memory.add(final_field, user_vec, response_vec, self.scaffold.mood)
        # Update nested memory (all timescales)
        self.nested_memory.update(final_field, self.scaffold.mood)

        # Meta-monitor update
        meta_messages = []
        if self.turn_count % META_INTERVAL == 0:
            class FieldProxy:
                pass
            proxy = FieldProxy()
            proxy.last_response_length = len(response_words)
            proxy.repetition_ratio = 1.0 - unique_ratio if response_words else 0
            proxy.loop_detected = unique_ratio < 0.3 and len(response_words) > 3
            proxy.topic_drift = False
            # Input complexity for voice mode detection
            input_words = user_input.lower().split()
            proxy.input_complexity = 0
            if any(w in user_input for w in ["?", "what", "why", "how", "when", "where", "who"]):
                proxy.input_complexity += 2
            if any(w in input_words for w in ["because", "so", "if", "then", "therefore", "since"]):
                proxy.input_complexity += 2
            proxy.input_complexity += min(len(input_words) // 4, 3)
            # User frustration detection
            proxy.user_frustration = any(w in input_words for w in ["no", "not", "wrong", "bad", "stop", "hate", "stupid"])

            # Use presence-derived rating for status display
            self.rating_history.append(implicit_rating)
            meta_messages = self.meta_monitor.update(presence, proxy,
                                                      self.speaker_regions, self.presence_signal, self.dynamic_separation)
            if meta_messages:
                for msg in meta_messages:
                    print(f"\n[{msg}]")

        # Objective function: continuous gradient drift, every turn
        self.state = self.apply_gradient_step(self.state, learning_rate=0.015)
        self.update_prediction_error()
        self.record_objective()

        return response

    def rate_response(self, rating):
        self.total_rating += rating
        self.rating_count += 1
        self.rating_history.append(float(rating))
        self.scaffold.update_mood(rating)
        # Update speaker regions with explicit rating
        self.speaker_regions.update_target_separation(rating)
        # Presence signal also learns from explicit ratings
        self.presence_signal.presence_score = rating / 5.0

        # Learning from failure (and success): punish/reward the exact words and
        # transitions used in the response that just got rated, not just the
        # global mood/separation scalars. This logic already existed in the
        # codebase but was stranded in a method nothing ever called.
        response_words = [strip_punct(w) for w in self.last_response.lower().split() if strip_punct(w)]
        for word in response_words:
            if word not in STRUCTURAL_WORDS:
                if rating >= 4:
                    self.word_strength[word] *= 1.1
                elif rating <= 2:
                    self.word_strength[word] *= 0.7
                self.word_strength[word] = max(0.1, min(3.0, self.word_strength[word]))
        for i in range(len(response_words) - 1):
            self.bigram_system.observe(response_words[i], response_words[i + 1], float(rating))
        self.self_monitor.record_strategy("default", float(rating))

        # Give associative memory a strong, targeted signal about THIS exact
        # response, on top of the soft ambient presence signal it gets every turn.
        if response_words:
            response_vec = phrase_vector(response_words)
            self.associative_memory.observe(response_vec, rating / 5.0)

    # observe_presence was dead code (never called, and referenced an undefined
    # variable). Its intended logic — presence-native ambient learning — now
    # lives inline in generate_response, correctly paired with self.last_response.

    def status(self):
        avg_rating = self.total_rating / self.rating_count if self.rating_count > 0 else 0
        entropy = self._field_entropy(np.mean(list(self.word_vectors.values()), axis=0)) if self.word_vectors else 0
        voice = self.meta_monitor.get_active_settings().get("voice_mode", "fluent")
        lines = [
            "=" * 50,
            "  ALL MY'ND v7.0 --- Meta-Monitor + Stacked Voice + Calculus + Objective Drift",
            "=" * 50,
            f"  Turns: {self.turn_count}",
            f"  Avg Rating: {avg_rating:.2f}",
            f"  Words: {len(self.word_vectors)}",
            f"  Phrases: {len(self.phrase_system.phrases)}",
            f"  Candidates: {len(self.phrase_system.candidates)}",
            f"  Field Entropy: {entropy:.3f}",
            f"  Objective: {self.compute_objective():.3f} (curiosity={self.get_curiosity_score():.2f}, surprise={(np.mean(self.prediction_error_history) if self.prediction_error_history else 0.0):.3f})",
            f"  Mood: valence={self.scaffold.mood['valence']:.2f}, arousal={self.scaffold.mood['arousal']:.2f}",
            f"  Field Memory: {len(self.field_memory.buffer)} states",
            f"  Trajectory: {np.linalg.norm(self.field_memory.get_field_trajectory()):.3f}",
            f"  Pause Steps: {self.the_pause.base_steps}-{self.the_pause.max_steps}",
            f"  Dynamic Beam: {self.dynamic_threshold.min_beam}-{self.dynamic_threshold.max_beam}",
            self.nested_memory.status(),
            self.associative_memory.status(),
            self.calculus.status(),
            f"  Active Voice: {voice.upper()}",
            self.speaker_regions.status(),
            self.presence_signal.status(),
            self.dynamic_separation.status(),
            "-" * 50,
            self.pragmatic.status(),
            "-" * 50,
            self.meta_monitor.status(),
            f"  Confirmed Sayings: {list(self.grammar_scaffold.get_confirmed_shapes().keys())}",
            "=" * 50,
        ]
        return "\n".join(lines)

    def dream(self):
        return self.idle_mind.dream()

    def decay(self):
        self.phrase_system.decay()
        self.bigram_system.decay()
        for word in list(self.word_strength.keys()):
            self.word_strength[word] *= 0.9999
            if self.word_strength[word] < 0.1:
                del self.word_strength[word]


# ═══════════════════════════════════════════════════════════════════════════════
# PERSISTENCE
# ═══════════════════════════════════════════════════════════════════════════════

def save_mind(field, path="mind_v60.json"):
    data = {
        "word_strength": dict(field.word_strength),
        "phrases": {sig: {"surface": p.surface, "frequency": p.frequency,
                          "rating_history": p.rating_history}
                    for sig, p in field.phrase_system.phrases.items()},
        "candidates": {sig: {"count": c["count"], "total_rating": c["total_rating"]}
                       for sig, c in field.phrase_system.candidates.items()},
        "bigrams": {w1: dict(w2s) for w1, w2s in field.bigram_system.transitions.items()},
        "pragmatic": {w: dict(roles) for w, roles in field.pragmatic.word_pragmatic.items()},
        "correction_words": list(field.pragmatic.correction_words),
        "turn_count": field.turn_count,
        "total_rating": field.total_rating,
        "rating_count": field.rating_count,
        "mood": field.scaffold.mood,
        "associative_memory": field.associative_memory.to_dict(),
        "dynamic_separation": {
            "current_separation": float(field.dynamic_separation.current_separation),
            "target_separation": float(field.dynamic_separation.target_separation),
            "alignment_score": float(field.dynamic_separation.alignment_score)
        },
        "presence_signal": {
            "presence_score": field.presence_signal.presence_score,
            "avg_message_length": field.presence_signal.avg_message_length,
            "topic_returns": dict(field.presence_signal.topic_returns),
            "turns_in_session": field.presence_signal.turns_in_session
        },
        "speaker_regions": {
            "user_centroid": field.speaker_regions.user_centroid.tolist(),
            "self_centroid": field.speaker_regions.self_centroid.tolist(),
            "user_count": field.speaker_regions.user_count,
            "self_count": field.speaker_regions.self_count,
            "target_separation": field.speaker_regions.target_separation
        },
        "meta_monitor": {
            "turn_count": field.meta_monitor.turn_count,
            "parameters": {
                name: {
                    "is_layered": p.is_layered,
                    "current_value": p.current_value,
                    "pain_score": p.pain_score,
                    "flat_only_until": p.flat_only_until,
                    "rating_by_setting": {str(k): v for k, v in p.rating_by_setting.items()}
                }
                for name, p in field.meta_monitor.parameters.items()
            }
        }
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

def load_mind(field, path="mind_v60.json"):
    if not os.path.exists(path):
        return
    with open(path, "r") as f:
        data = json.load(f)
    field.word_strength.update(data.get("word_strength", {}))
    for word in data.get("word_strength", {}):
        field._get_or_create_vector(word)
    for sig, p_data in data.get("phrases", {}).items():
        words = p_data["surface"].split()
        pvec = phrase_vector(words)
        field.phrase_system.phrases[sig] = Phrase(
            surface=p_data["surface"], vector=pvec,
            frequency=p_data["frequency"], rating_history=p_data.get("rating_history", [])
        )
        field.phrase_vectors[sig] = pvec
    for sig, c_data in data.get("candidates", {}).items():
        words = sig.split()
        field.phrase_system.candidates[sig] = {
            "count": c_data["count"],
            "total_rating": c_data["total_rating"],
            "constituents": [(w, word_vector(w)) for w in words]
        }
    for w1, w2s in data.get("bigrams", {}).items():
        field.bigram_system.transitions[w1].update(w2s)
    for word, roles in data.get("pragmatic", {}).items():
        field.pragmatic.word_pragmatic[word].update(roles)
    field.pragmatic.correction_words.update(data.get("correction_words", []))
    field.turn_count = data.get("turn_count", 0)
    field.total_rating = data.get("total_rating", 0.0)
    field.rating_count = data.get("rating_count", 0)
    if "mood" in data:
        field.scaffold.mood.update(data["mood"])
    if "associative_memory" in data:
        field.associative_memory.from_dict(data["associative_memory"])
    dsep_data = data.get("dynamic_separation", {})
    if dsep_data:
        field.dynamic_separation.current_separation = dsep_data.get("current_separation", 0.5)
        field.dynamic_separation.target_separation = dsep_data.get("target_separation", 0.5)
        field.dynamic_separation.alignment_score = dsep_data.get("alignment_score", 0.5)
    presence_data = data.get("presence_signal", {})
    if presence_data:
        field.presence_signal.presence_score = presence_data.get("presence_score", 0.5)
        field.presence_signal.avg_message_length = presence_data.get("avg_message_length", 5.0)
        field.presence_signal.topic_returns.update(presence_data.get("topic_returns", {}))
        field.presence_signal.turns_in_session = presence_data.get("turns_in_session", 0)
    speaker_data = data.get("speaker_regions", {})
    if speaker_data:
        field.speaker_regions.user_centroid = np.array(speaker_data.get("user_centroid", [0.0]*DIM), dtype=np.float32)
        field.speaker_regions.self_centroid = np.array(speaker_data.get("self_centroid", [0.0]*DIM), dtype=np.float32)
        field.speaker_regions.user_count = speaker_data.get("user_count", 0)
        field.speaker_regions.self_count = speaker_data.get("self_count", 0)
        field.speaker_regions.target_separation = speaker_data.get("target_separation", 0.5)
    meta_data = data.get("meta_monitor", {})
    if meta_data:
        field.meta_monitor.base.turn_count = meta_data.get("turn_count", 0)
        for name, p_data in meta_data.get("parameters", {}).items():
            if name in field.meta_monitor.parameters:
                param = field.meta_monitor.parameters[name]
                param.is_layered = p_data.get("is_layered", False)
                param.current_value = p_data.get("current_value", param.default_value)
                param.pain_score = p_data.get("pain_score", 0.0)
                param.flat_only_until = p_data.get("flat_only_until", 0)
                for setting_str, ratings in p_data.get("rating_by_setting", {}).items():
                    try:
                        setting = eval(setting_str)
                    except:
                        setting = setting_str
                    param.rating_by_setting[setting] = ratings

def main():
    print("\n" + "=" * 50)
    print("  ALL MY'ND v7.0")
    print("  The Meta-Monitor + Stacked Voice")
    print("=" * 50)
    print("\n  Type 'status' for mind state")
    print("  Type 'save' to persist")
    print("  Type 'quit' to exit")
    print("  Type /rate1-5 or #rate1-5 to rate (hidden)")
    print("  Meta-monitor runs every 10 turns")
    print("=" * 50 + "\n")

    field = StructuredSemanticField()
    load_mind(field)

    while True:
        try:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue
            if user_input.lower() == "quit":
                save_mind(field)
                print("\nMind saved. Goodbye.")
                break
            if user_input.lower() == "status":
                print("\n" + field.status())
                continue
            if user_input.lower() == "save":
                save_mind(field)
                print("Mind saved.")
                continue
            if user_input.lower() == "dream":
                field.dream()
                print("\n[The mind breathes alone]")
                continue

            response = field.generate_response(user_input)
            print(f"\nMind: {response} ▓")

            # Hidden rating mode — type /rate1-5 or #rate1-5 to rate
            user_continue = input("[Press Enter to continue]: ").strip()
            if user_continue:
                # Check for rating command
                rating_match = None
                if user_continue.startswith("/rate") or user_continue.startswith("#rate"):
                    prefix = "/rate" if user_continue.startswith("/rate") else "#rate"
                    try:
                        rating = int(user_continue[len(prefix):])
                        if 1 <= rating <= 5:
                            field.rate_response(rating)
                            print(f"Rated: {rating}")
                        else:
                            print("Rating must be 1-5")
                    except ValueError:
                        # Treat as next message
                        print("[Treating as next message]")
                        response = field.generate_response(user_continue)
                        print(f"\nMind: {response} ▓")
                else:
                    # Treat as next message
                    print("[Treating as next message]")
                    response = field.generate_response(user_continue)
                    print(f"\nMind: {response} ▓")

            field.decay()

        except KeyboardInterrupt:
            print("\n\nInterrupted. Saving...")
            save_mind(field)
            break
        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()