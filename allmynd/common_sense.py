#!/usr/bin/env python3
"""Common Sense 0.5.0 — tiny offline typed knowledge space.

Standard-library only. No eval, network access, or third-party dependencies.
Run: python myndspace.py --self-test
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, Mapping, Optional, Tuple, Union

__version__ = "0.5.0"
_SCHEMA_VERSION = 1
_MAX_DEPTH = 64
_MAX_ATOMS = 100_000
_MAX_INFERENCE_WORK = 50_000


@dataclass(frozen=True)
class Atom:
    """An immutable typed node or link in the knowledge space."""
    type: str
    name: str
    children: Tuple[Union["Atom", "Var"], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.type, str) or not self.type.strip():
            raise ValueError("Atom type must be a non-empty string")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Atom name must be a non-empty string")
        if not isinstance(self.children, tuple) or not all(isinstance(x, (Atom, Var)) for x in self.children):
            raise TypeError("Atom children must be Atom or Var objects")

    @classmethod
    def concept(cls, name: str, type: str = "Concept") -> "Atom":
        return cls(type, name)

    @classmethod
    def link(cls, relation: str, *members: "Atom", type: str = "Relation") -> "Atom":
        return cls(type, relation, tuple(members))

    def to_dict(self, _depth: int = 0) -> dict:
        if _depth > _MAX_DEPTH:
            raise ValueError("Atom nesting exceeds maximum depth")
        return {"type": self.type, "name": self.name,
                "children": [child.to_dict(_depth + 1) for child in self.children]}

    @classmethod
    def from_dict(cls, data: object, _depth: int = 0) -> "Atom":
        if _depth > _MAX_DEPTH:
            raise ValueError("Atom nesting exceeds maximum depth")
        if not isinstance(data, dict) or set(data) != {"type", "name", "children"}:
            raise ValueError("Malformed atom record")
        children = data["children"]
        if not isinstance(children, list):
            raise ValueError("Atom children must be a list")
        return cls(data["type"], data["name"],
                   tuple(cls.from_dict(child, _depth + 1) for child in children))


@dataclass(frozen=True)
class Var:
    """A named query variable. Variables are query-only, never stored as facts."""
    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Variable name must be non-empty")


Pattern = Union[Atom, Var]
Binding = Dict[str, Atom]


@dataclass(frozen=True)
class Evidence:
    """Inspectable support or opposition for one grounded claim."""

    evidence_id: str
    source: str
    kind: str = "observation"
    confidence: float = 1.0
    timestamp: Optional[str] = None
    supports: bool = True
    withdrawn: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.evidence_id, str) or not self.evidence_id.strip():
            raise ValueError("Evidence ID must be non-empty")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("Evidence source must be non-empty")
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("Evidence kind must be non-empty")
        if not isinstance(self.confidence, (int, float)) or isinstance(self.confidence, bool):
            raise TypeError("Evidence confidence must be numeric")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("Evidence confidence must be between 0 and 1")
        if self.timestamp is not None and not isinstance(self.timestamp, str):
            raise TypeError("Evidence timestamp must be a string or None")
        if not isinstance(self.supports, bool) or not isinstance(self.withdrawn, bool):
            raise TypeError("Evidence flags must be boolean")

    def to_dict(self) -> dict:
        return {
            "evidence_id": self.evidence_id,
            "source": self.source,
            "kind": self.kind,
            "confidence": float(self.confidence),
            "timestamp": self.timestamp,
            "supports": self.supports,
            "withdrawn": self.withdrawn,
        }

    @classmethod
    def from_dict(cls, data: object) -> "Evidence":
        if not isinstance(data, dict):
            raise ValueError("Malformed evidence record")
        required = {"evidence_id", "source", "kind", "confidence", "timestamp", "supports", "withdrawn"}
        if set(data) != required:
            raise ValueError("Malformed evidence record")
        return cls(
            evidence_id=data["evidence_id"],
            source=data["source"],
            kind=data["kind"],
            confidence=data["confidence"],
            timestamp=data["timestamp"],
            supports=data["supports"],
            withdrawn=data["withdrawn"],
        )


@dataclass(frozen=True)
class Hypothesis:
    """One explicitly named possibility with a normalized weight."""

    hypothesis_id: str
    claim: Atom
    weight: float

    def __post_init__(self) -> None:
        if not isinstance(self.hypothesis_id, str) or not self.hypothesis_id.strip():
            raise ValueError("Hypothesis ID must be non-empty")
        if not isinstance(self.claim, Atom):
            raise TypeError("Hypothesis claim must be an Atom")
        if not isinstance(self.weight, (int, float)) or isinstance(self.weight, bool):
            raise TypeError("Hypothesis weight must be numeric")
        if not math.isfinite(float(self.weight)) or float(self.weight) < 0.0:
            raise ValueError("Hypothesis weight must be finite and non-negative")

    def to_dict(self) -> dict:
        return {
            "hypothesis_id": self.hypothesis_id,
            "claim": self.claim.to_dict(),
            "weight": float(self.weight),
        }

    @classmethod
    def from_dict(cls, data: object) -> "Hypothesis":
        if not isinstance(data, dict) or set(data) != {"hypothesis_id", "claim", "weight"}:
            raise ValueError("Malformed hypothesis record")
        return cls(data["hypothesis_id"], Atom.from_dict(data["claim"]), data["weight"])


class HypothesisSet:
    """A small, explicit probability distribution over competing possibilities.

    Weights are normalized after insertion or reweighting. This class does not
    infer claims, choose a winner automatically, or mutate the knowledge space.
    ``collapse`` is an explicit caller action and returns one hypothesis only.
    """

    def __init__(self, hypotheses: Iterable[Hypothesis] = ()) -> None:
        self._weights: Dict[str, Hypothesis] = {}
        self._priors: Dict[str, float] = {}
        self._provenance: Dict[str, Tuple[str, ...]] = {}
        self._evidence_records: Dict[str, Tuple[Evidence, ...]] = {}
        for hypothesis in hypotheses:
            if not isinstance(hypothesis, Hypothesis):
                raise TypeError("HypothesisSet accepts Hypothesis objects")
            if hypothesis.hypothesis_id in self._weights:
                raise ValueError("Duplicate hypothesis ID")
            self._weights[hypothesis.hypothesis_id] = hypothesis
            self._provenance[hypothesis.hypothesis_id] = ()
        self._normalize()
        self._priors = {item.hypothesis_id: item.weight for item in self.hypotheses()}

    def add(self, hypothesis: Hypothesis) -> None:
        if not isinstance(hypothesis, Hypothesis):
            raise TypeError("HypothesisSet accepts Hypothesis objects")
        if hypothesis.hypothesis_id in self._weights:
            raise ValueError("Duplicate hypothesis ID")
        self._weights[hypothesis.hypothesis_id] = hypothesis
        self._provenance[hypothesis.hypothesis_id] = ()
        self._normalize()
        self._priors = {item.hypothesis_id: item.weight for item in self.hypotheses()}

    def _normalize(self) -> None:
        total = sum(float(item.weight) for item in self._weights.values())
        if self._weights and total <= 0.0:
            raise ValueError("Hypothesis weights must have a positive total")
        if total > 0.0:
            self._weights = {
                item.hypothesis_id: Hypothesis(item.hypothesis_id, item.claim, float(item.weight) / total)
                for item in self._weights.values()
            }

    def hypotheses(self) -> Tuple[Hypothesis, ...]:
        return tuple(self._weights[key] for key in sorted(self._weights))

    def to_dict(self) -> dict:
        return {
            "hypotheses": [item.to_dict() for item in self.hypotheses()],
            "priors": dict(self._priors),
            "provenance": {
                hypothesis_id: list(self._provenance.get(hypothesis_id, ()))
                for hypothesis_id in sorted(self._weights)
            },
            "evidence": {
                hypothesis_id: [record.to_dict() for record in self._evidence_records.get(hypothesis_id, ())]
                for hypothesis_id in sorted(self._evidence_records)
            },
        }

    @classmethod
    def from_dict(cls, data: object) -> "HypothesisSet":
        if not isinstance(data, dict) or not {"hypotheses"}.issubset(data) or set(data) - {"hypotheses", "priors", "provenance", "evidence"}:
            raise ValueError("Malformed hypothesis set")
        items = data["hypotheses"]
        if not isinstance(items, list):
            raise ValueError("Malformed hypothesis set")
        result = cls(Hypothesis.from_dict(item) for item in items)
        priors = data.get("priors", {item.hypothesis_id: item.weight for item in result.hypotheses()})
        if not isinstance(priors, dict) or set(priors) != set(result._weights):
            raise ValueError("Malformed hypothesis priors")
        if any(not isinstance(value, (int, float)) or isinstance(value, bool) or float(value) < 0.0 for value in priors.values()):
            raise ValueError("Malformed hypothesis priors")
        result._priors = {key: float(value) for key, value in priors.items()}
        provenance = data.get("provenance", {})
        if not isinstance(provenance, dict):
            raise ValueError("Malformed hypothesis provenance")
        for hypothesis_id, evidence_ids in provenance.items():
            if hypothesis_id not in result._weights or not isinstance(evidence_ids, list) or not all(isinstance(item, str) for item in evidence_ids):
                raise ValueError("Malformed hypothesis provenance")
            result._provenance[hypothesis_id] = tuple(dict.fromkeys(evidence_ids))
        evidence_records = data.get("evidence", {})
        if not isinstance(evidence_records, dict):
            raise ValueError("Malformed hypothesis evidence")
        for hypothesis_id, records in evidence_records.items():
            if hypothesis_id not in result._weights or not isinstance(records, list):
                raise ValueError("Malformed hypothesis evidence")
            result._evidence_records[hypothesis_id] = tuple(Evidence.from_dict(item) for item in records)
        return result

    def reweight(self, likelihoods: Mapping[str, float]) -> None:
        if not isinstance(likelihoods, Mapping):
            raise TypeError("Likelihoods must be a mapping")
        updated = {}
        for hypothesis in self.hypotheses():
            likelihood = likelihoods.get(hypothesis.hypothesis_id, 1.0)
            if not isinstance(likelihood, (int, float)) or isinstance(likelihood, bool):
                raise TypeError("Likelihoods must be numeric")
            if not math.isfinite(float(likelihood)) or float(likelihood) < 0.0:
                raise ValueError("Likelihoods must be finite and non-negative")
            updated[hypothesis.hypothesis_id] = Hypothesis(
                hypothesis.hypothesis_id,
                hypothesis.claim,
                float(hypothesis.weight) * float(likelihood),
            )
        self._weights = updated
        self._normalize()

    def reweight_from_evidence(
        self, evidence_by_hypothesis: Mapping[str, Iterable[Evidence]]
    ) -> None:
        """Reweight alternatives from explicitly assigned evidence records.

        Evidence is not guessed or attached by claim similarity. Callers must
        map each hypothesis ID to its relevant records. Supporting evidence
        contributes its confidence; opposing evidence contributes
        ``1 - confidence``. The alternatives remain present and no collapse
        occurs.
        """
        if not isinstance(evidence_by_hypothesis, Mapping):
            raise TypeError("Evidence assignments must be a mapping")
        assignments: Dict[str, Tuple[Evidence, ...]] = {}
        for hypothesis_id, records in evidence_by_hypothesis.items():
            if hypothesis_id not in self._weights:
                raise KeyError(hypothesis_id)
            if isinstance(records, (str, bytes)):
                raise TypeError("Evidence assignments must contain Evidence records")
            materialized = tuple(records)
            if any(not isinstance(record, Evidence) for record in materialized):
                raise TypeError("Evidence assignments must contain Evidence records")
            assignments[hypothesis_id] = materialized
        self._evidence_records.update(assignments)
        updated: Dict[str, Hypothesis] = {}
        for hypothesis in self.hypotheses():
            records = self._evidence_records.get(hypothesis.hypothesis_id, ())
            likelihood = 1.0
            for record in records:
                if record.withdrawn:
                    continue
                confidence = float(record.confidence)
                likelihood *= confidence if record.supports else 1.0 - confidence
            updated[hypothesis.hypothesis_id] = Hypothesis(
                hypothesis.hypothesis_id,
                hypothesis.claim,
                self._priors[hypothesis.hypothesis_id] * likelihood,
            )
        self._weights = updated
        self._normalize()
        for hypothesis_id, records in self._evidence_records.items():
            self._provenance[hypothesis_id] = tuple(dict.fromkeys(
                self._provenance.get(hypothesis_id, ())
                + tuple(record.evidence_id for record in records)
            ))

    def evidence_ids_for(self, hypothesis_id: str) -> Tuple[str, ...]:
        if not isinstance(hypothesis_id, str) or hypothesis_id not in self._weights:
            raise KeyError(hypothesis_id)
        return self._provenance.get(hypothesis_id, ())

    def provenance(self) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
        return tuple(
            (hypothesis_id, self.evidence_ids_for(hypothesis_id))
            for hypothesis_id in sorted(self._weights)
        )

    def entropy(self) -> float:
        return -sum(
            float(item.weight) * math.log(float(item.weight))
            for item in self._weights.values()
            if item.weight > 0.0
        )

    def collapse(self) -> Hypothesis:
        if not self._weights:
            raise ValueError("Cannot collapse an empty hypothesis set")
        # Ties choose the lexicographically first ID, but collapse remains an
        # explicit caller action and never occurs during reweighting.
        return min(self.hypotheses(), key=lambda item: (-item.weight, item.hypothesis_id))


@dataclass(frozen=True)
class Consultation:
    """A read-only adapter result combining a match with epistemic context."""

    atom: Atom
    bindings: Binding
    status: str
    evidence: Tuple[Evidence, ...]


@dataclass(frozen=True)
class HypothesisConsultation:
    """Read-only uncertainty context returned to an external caller."""

    hypotheses: Tuple[Hypothesis, ...]
    entropy: float
    provenance: Tuple[Tuple[str, Tuple[str, ...]], ...]


@dataclass(frozen=True)
class ResearchRequest:
    """A question that may be investigated, but never implies investigation."""

    request_id: str
    question: str
    requester: str = "ALL MY'ND"
    purpose: str = "answer"
    max_results: int = 3
    allow_network: bool = False

    def __post_init__(self) -> None:
        for value, label in ((self.request_id, "Request ID"), (self.question, "Question"), (self.requester, "Requester"), (self.purpose, "Purpose")):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} must be non-empty")
        if not isinstance(self.max_results, int) or isinstance(self.max_results, bool) or self.max_results < 1:
            raise ValueError("Research result limit must be a positive integer")
        if not isinstance(self.allow_network, bool):
            raise TypeError("Research network permission must be boolean")


@dataclass(frozen=True)
class ResearchDecision:
    """The mind's choice about whether a research request should proceed."""

    request_id: str
    action: str
    reason: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("Decision request ID must be non-empty")
        if self.action not in {"decline", "defer", "ask_user", "investigate"}:
            raise ValueError("Unsupported research decision")
        if not isinstance(self.reason, str):
            raise TypeError("Research decision reason must be a string")


@dataclass(frozen=True)
class ResearchResult:
    """A provisional sourced result; it is not knowledge until promoted."""

    result_id: str
    request_id: str
    provider: str
    retrieved_at: str
    content: str
    source_uri: Optional[str] = None
    excerpt: Optional[str] = None
    confidence: float = 0.5
    corroborates: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for value, label in ((self.result_id, "Result ID"), (self.request_id, "Result request ID"), (self.provider, "Research provider"), (self.retrieved_at, "Retrieval timestamp"), (self.content, "Research content")):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} must be non-empty")
        if self.source_uri is not None and not isinstance(self.source_uri, str):
            raise TypeError("Research source URI must be a string or None")
        if self.excerpt is not None and not isinstance(self.excerpt, str):
            raise TypeError("Research excerpt must be a string or None")
        if not isinstance(self.confidence, (int, float)) or isinstance(self.confidence, bool) or not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("Research confidence must be between 0 and 1")
        if not isinstance(self.corroborates, tuple) or not all(isinstance(item, str) and item.strip() for item in self.corroborates):
            raise TypeError("Research corroboration IDs must be a tuple of non-empty strings")


class ResearchGate:
    """Offline-first protocol for optional, explicitly controlled research."""

    def __init__(self) -> None:
        self._decisions: Dict[str, ResearchDecision] = {}
        self._results: Dict[str, ResearchResult] = {}

    def decide(self, request: ResearchRequest, action: str, reason: str = "") -> ResearchDecision:
        if not isinstance(request, ResearchRequest):
            raise TypeError("decide requires a ResearchRequest")
        decision = ResearchDecision(request.request_id, action, reason)
        self._decisions[request.request_id] = decision
        return decision

    def submit(self, result: ResearchResult) -> ResearchResult:
        """Accept a provisional result without storing it in a Space."""
        if not isinstance(result, ResearchResult):
            raise TypeError("submit requires a ResearchResult")
        decision = self._decisions.get(result.request_id)
        if decision is None or decision.action != "investigate":
            raise PermissionError("Research result requires an investigate decision")
        if result.result_id in self._results:
            raise ValueError(f"Duplicate research result ID: {result.result_id}")
        self._results[result.result_id] = result
        return result

    def provisional_evidence(self, result_id: str) -> Evidence:
        """Convert a submitted result into evidence without recording a claim."""
        result = self._results.get(result_id)
        if result is None:
            raise KeyError(f"Unknown research result ID: {result_id}")
        source = result.provider if result.source_uri is None else f"{result.provider}:{result.source_uri}"
        return Evidence(
            evidence_id=f"research:{result.result_id}",
            source=source,
            kind="research",
            confidence=result.confidence,
            timestamp=result.retrieved_at,
        )

    def apply_to_hypotheses(
        self,
        hypotheses: HypothesisSet,
        result_id: str,
        hypothesis_id: str,
        claim: Atom,
        prior_weight: float = 1.0,
    ) -> Evidence:
        """Add one research result as provisional support for a possibility.

        This changes only the supplied HypothesisSet. It never records the
        claim in a Space; deliberate promotion through ``promote`` remains a
        separate action.
        """
        if not isinstance(hypotheses, HypothesisSet):
            raise TypeError("apply_to_hypotheses requires a HypothesisSet")
        if not isinstance(claim, Atom):
            raise TypeError("Hypothesis claim must be an Atom")
        if not isinstance(hypothesis_id, str) or not hypothesis_id.strip():
            raise ValueError("Hypothesis ID must be non-empty")
        result = self._results.get(result_id)
        if result is None:
            raise KeyError(f"Unknown research result ID: {result_id}")
        existing = {item.hypothesis_id: item for item in hypotheses.hypotheses()}
        if hypothesis_id in existing and existing[hypothesis_id].claim != claim:
            raise ValueError("Existing hypothesis claim does not match research claim")
        if hypothesis_id not in existing:
            hypotheses.add(Hypothesis(hypothesis_id, claim, prior_weight))
        evidence = self.provisional_evidence(result_id)
        hypotheses.reweight_from_evidence({hypothesis_id: (evidence,)})
        return evidence

    def promote(self, space: "Space", atom: Atom, result_id: str) -> Evidence:
        """Deliberately record a submitted result as support for a claim."""
        if not isinstance(space, Space):
            raise TypeError("promote requires a Space")
        evidence = self.provisional_evidence(result_id)
        space.record(atom, evidence)
        return evidence


@dataclass(frozen=True)
class Inference:
    """A derived conclusion and the stored facts that support it."""
    conclusion: Atom
    premises: Tuple[Atom, ...]
    rule: str = "transitive-chain"
    supporting: Tuple["Inference", ...] = ()
    evidence_ids: Tuple[str, ...] = ()

    def explain(self) -> str:
        chain = " AND ".join(_display(premise) for premise in self.premises)
        result = f"{_display(self.conclusion)} BECAUSE {chain} (rule: {self.rule})"
        if self.evidence_ids:
            result += f" [evidence: {', '.join(self.evidence_ids)}]"
        if self.supporting:
            details = "\n".join("  " + line for proof in self.supporting for line in proof.explain().splitlines())
            result += "\n" + details
        return result


@dataclass(frozen=True)
class PipelineStage:
    """One named, inspectable step in a reasoning pass."""

    name: str
    results: Tuple[object, ...]


@dataclass(frozen=True)
class PipelineResult:
    """Read-only output preserving the order of reasoning operations."""

    stages: Tuple[PipelineStage, ...]

    def stage(self, name: str) -> PipelineStage:
        for item in self.stages:
            if item.name == name:
                return item
        raise KeyError(name)


class ReasoningPipeline:
    """Run selected reasoning capabilities in an explicit fixed order.

    The pipeline only observes the supplied Space. It never stores derived
    facts, updates hypotheses, or collapses possibilities automatically.
    """

    def __init__(self, space: "Space") -> None:
        if not isinstance(space, Space):
            raise TypeError("ReasoningPipeline requires a Space")
        self.space = space

    def run(
        self,
        pattern: Optional[Pattern] = None,
        relation: Optional[str] = None,
        rules: Iterable[Rule] = (),
        hypotheses: Optional[HypothesisSet] = None,
        limit: int = 1000,
        max_depth: int = 8,
        max_derived: int = 1000,
        max_work: int = _MAX_INFERENCE_WORK,
    ) -> PipelineResult:
        if pattern is not None and not isinstance(pattern, (Atom, Var)):
            raise TypeError("Pipeline lookup pattern must be an Atom or Var")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("Pipeline result limit must be a positive integer")
        stages: list[PipelineStage] = []
        if pattern is not None:
            stages.append(PipelineStage("lookup", tuple(self.space.query(pattern, limit=limit))))
        if relation is not None:
            stages.append(PipelineStage(
                "transitive",
                self.space.infer_transitive(
                    relation,
                    max_depth=max_depth,
                    max_derived=max_derived,
                    max_work=max_work,
                ),
            ))
        rule_list = tuple(rules)
        if rule_list:
            stages.append(PipelineStage(
                "rules",
                self.space.infer_forward(
                    rule_list,
                    max_rounds=max_depth,
                    max_derived=max_derived,
                    max_work=max_work,
                ),
            ))
        if hypotheses is not None:
            if not isinstance(hypotheses, HypothesisSet):
                raise TypeError("Pipeline hypotheses must be a HypothesisSet")
            stages.append(PipelineStage(
                "hypotheses",
                (HypothesisConsultation(
                    hypotheses=hypotheses.hypotheses(),
                    entropy=hypotheses.entropy(),
                    provenance=hypotheses.provenance(),
                ),),
            ))
        return PipelineResult(tuple(stages))


@dataclass(frozen=True)
class Rule:
    """A safe declarative rewrite from a pattern to an expression."""
    pattern: Pattern
    replacement: Pattern
    name: str = "rewrite"

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, (Atom, Var)):
            raise TypeError("Rule pattern must be an Atom or Var")
        if not isinstance(self.replacement, (Atom, Var)):
            raise TypeError("Rule replacement must be an Atom or Var")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Rule name must be non-empty")

    def apply(self, value: Atom) -> Optional[Atom]:
        """Apply the rule to one grounded expression, if it matches."""
        if not isinstance(value, Atom) or _contains_var(value):
            raise TypeError("Rules can only rewrite grounded Atom values")
        bindings = _match(self.pattern, value, {})
        if bindings is None:
            return None
        return _substitute(self.replacement, bindings)

    def rewrite_expression(self, value: Atom, max_depth: int = 64) -> Tuple[Atom, bool]:
        """Rewrite matching nodes once, including inside nested expressions."""
        if not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth < 0:
            raise ValueError("Rewrite depth must be a non-negative integer")
        return self._rewrite_expression(value, max_depth, 0)

    def _rewrite_expression(self, value: Atom, max_depth: int, depth: int) -> Tuple[Atom, bool]:
        rewritten = self.apply(value)
        if rewritten is not None:
            return rewritten, True
        if not value.children or depth >= max_depth:
            return value, False
        changed = False
        children = []
        for child in value.children:
            if not isinstance(child, Atom):
                raise TypeError("Stored expressions cannot contain variables")
            new_child, child_changed = self._rewrite_expression(child, max_depth, depth + 1)
            children.append(new_child)
            changed = changed or child_changed
        if not changed:
            return value, False
        return Atom(value.type, value.name, tuple(children)), True


def _match(pattern: Pattern, value: Atom, bindings: Binding) -> Optional[Binding]:
    if isinstance(pattern, Var):
        existing = bindings.get(pattern.name)
        if existing is not None and existing != value:
            return None
        result = dict(bindings)
        result[pattern.name] = value
        return result
    if not isinstance(pattern, Atom):
        raise TypeError("Patterns must contain only Atom and Var objects")
    if pattern.type != value.type or pattern.name != value.name:
        return None
    if len(pattern.children) != len(value.children):
        return None
    current = dict(bindings)
    for wanted, actual in zip(pattern.children, value.children):
        matched = _match(wanted, actual, current)
        if matched is None:
            return None
        current = matched
    return current


class Space:
    """A small set-like knowledge space with deterministic querying and JSON persistence."""
    def __init__(self, name: str = "default", transitive_relations: Iterable[str] = ()) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Space name must be non-empty")
        self.name = name
        self._atoms: set[Atom] = set()
        self._transitive_relations: set[str] = set()
        self._evidence: Dict[Atom, list[Evidence]] = {}
        for relation in transitive_relations:
            self.declare_transitive(relation)

    @property
    def transitive_relations(self) -> Tuple[str, ...]:
        """Return explicitly declared transitive relation names."""
        return tuple(sorted(self._transitive_relations))

    def declare_transitive(self, relation: str) -> None:
        """Declare that a relation may use the bounded transitive rule."""
        if not isinstance(relation, str) or not relation.strip():
            raise ValueError("Transitive relation name must be a non-empty string")
        self._transitive_relations.add(relation)

    def add(self, atom: Atom) -> bool:
        if not isinstance(atom, Atom) or _contains_var(atom):
            raise TypeError("Only fully grounded Atom objects can be stored")
        if len(self._atoms) >= _MAX_ATOMS and atom not in self._atoms:
            raise MemoryError("Knowledge space atom limit reached")
        before = len(self._atoms)
        self._atoms.add(atom)
        return len(self._atoms) != before

    def remove(self, atom: Atom) -> bool:
        if atom not in self._atoms:
            return False
        self._atoms.remove(atom)
        return True

    def contains(self, atom: Atom) -> bool:
        return atom in self._atoms

    def record(self, atom: Atom, evidence: Evidence) -> None:
        """Store a claim with explicit evidence, rejecting duplicate IDs."""
        if not isinstance(atom, Atom) or _contains_var(atom):
            raise TypeError("Only fully grounded Atom objects can be recorded")
        if not isinstance(evidence, Evidence):
            raise TypeError("record requires an Evidence object")
        if any(item.evidence_id == evidence.evidence_id for items in self._evidence.values() for item in items):
            raise ValueError(f"Duplicate evidence ID: {evidence.evidence_id}")
        self.add(atom)
        self._evidence.setdefault(atom, []).append(evidence)

    def evidence_for(self, atom: Atom, include_withdrawn: bool = True) -> Tuple[Evidence, ...]:
        """Return evidence for a claim in stable evidence-ID order."""
        if not isinstance(atom, Atom):
            raise TypeError("evidence_for requires an Atom")
        items = self._evidence.get(atom, ())
        if not include_withdrawn:
            items = tuple(item for item in items if not item.withdrawn)
        return tuple(sorted(items, key=lambda item: item.evidence_id))

    def evidence_ids_for(self, atom: Atom) -> Tuple[str, ...]:
        """Return active supporting evidence IDs for one claim."""
        return tuple(item.evidence_id for item in self.evidence_for(atom, include_withdrawn=False))

    def epistemic_status(self, atom: Atom) -> str:
        """Return established, unknown, disputed, false, or not investigated."""
        if not isinstance(atom, Atom):
            raise TypeError("epistemic_status requires an Atom")
        items = self.evidence_for(atom, include_withdrawn=False)
        if not items:
            if atom in self._evidence:
                return "unknown"
            return "established" if atom in self._atoms else "not investigated"
        positive = any(item.supports and item.confidence > 0 for item in items)
        negative = any(not item.supports and item.confidence > 0 for item in items)
        if positive and negative:
            return "disputed"
        if positive:
            return "established"
        if negative:
            return "false"
        return "unknown"

    def retract_evidence(self, evidence_id: str) -> Evidence:
        """Withdraw evidence while retaining its provenance for inspection."""
        if not isinstance(evidence_id, str) or not evidence_id.strip():
            raise ValueError("Evidence ID must be non-empty")
        for atom, items in self._evidence.items():
            for index, item in enumerate(items):
                if item.evidence_id == evidence_id:
                    if item.withdrawn:
                        return item
                    withdrawn = Evidence(
                        evidence_id=item.evidence_id,
                        source=item.source,
                        kind=item.kind,
                        confidence=item.confidence,
                        timestamp=item.timestamp,
                        supports=item.supports,
                        withdrawn=True,
                    )
                    items[index] = withdrawn
                    return withdrawn
        raise KeyError(f"Unknown evidence ID: {evidence_id}")

    def _available_fact(self, atom: Atom) -> bool:
        """Whether a stored claim may currently support an inference."""
        if atom not in self._atoms:
            return False
        items = self._evidence.get(atom)
        if items is None:
            return True  # Legacy facts remain compatible.
        return any(item.supports and not item.withdrawn and item.confidence > 0 for item in items)

    def __len__(self) -> int:
        return len(self._atoms)

    def atoms(self) -> Tuple[Atom, ...]:
        return tuple(sorted(self._atoms, key=_atom_sort_key))

    def query(self, pattern: Pattern, limit: int = 1000) -> list[Binding]:
        """Match a pattern against top-level stored atoms; results are deterministic."""
        if not isinstance(pattern, (Atom, Var)):
            raise TypeError("Query must be an Atom or Var")
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("Query limit must be a positive integer")
        results: list[Binding] = []
        for atom in self.atoms():
            found = _match(pattern, atom, {})
            if found is not None:
                results.append(found)
                if len(results) >= limit:
                    break
        return results

    def infer_transitive(
        self,
        relation: str,
        max_depth: int = 8,
        max_derived: int = 1000,
        max_work: int = _MAX_INFERENCE_WORK,
    ) -> Tuple[Inference, ...]:
        """Return bounded, explainable conclusions for a declared transitive relation.

        For a declared transitive relation, A relation B and B relation C
        derive A relation C. Only binary Relation atoms with the requested
        name participate. Undeclared relations produce no conclusions. Stored
        facts are never modified, cycles are ignored, and results are
        deterministic.
        """
        if not isinstance(relation, str) or not relation.strip():
            raise ValueError("Relation name must be a non-empty string")
        if not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth < 2:
            raise ValueError("max_depth must be an integer of at least 2")
        if not isinstance(max_derived, int) or isinstance(max_derived, bool) or max_derived < 1:
            raise ValueError("max_derived must be a positive integer")
        if not isinstance(max_work, int) or isinstance(max_work, bool) or max_work < 1:
            raise ValueError("max_work must be a positive integer")
        if relation not in self._transitive_relations:
            return ()

        adjacency: Dict[Atom, list[Tuple[Atom, Atom]]] = {}
        direct: set[Tuple[Atom, Atom]] = set()
        for fact in self.atoms():
            if not self._available_fact(fact):
                continue
            if fact.type != "Relation" or fact.name != relation or len(fact.children) != 2:
                continue
            left, right = fact.children
            if not isinstance(left, Atom) or not isinstance(right, Atom):
                continue
            adjacency.setdefault(left, []).append((right, fact))
            direct.add((left, right))

        inferred: Dict[Tuple[Atom, Atom], Inference] = {}
        work = 0
        for source in sorted(adjacency, key=_atom_sort_key):
            queue = deque([(source, tuple(), frozenset((source,)))])
            reached = {source}
            while queue:
                work += 1
                if work > max_work:
                    ordered = sorted(inferred, key=lambda pair: (_atom_sort_key(pair[0]), _atom_sort_key(pair[1])))
                    return tuple(inferred[key] for key in ordered)
                current, path, path_nodes = queue.popleft()
                if len(path) >= max_depth:
                    continue
                for target, fact in adjacency.get(current, ()):
                    work += 1
                    if work > max_work:
                        ordered = sorted(inferred, key=lambda pair: (_atom_sort_key(pair[0]), _atom_sort_key(pair[1])))
                        return tuple(inferred[key] for key in ordered)
                    if target in path_nodes:
                        continue
                    next_path = path + (fact,)
                    if len(next_path) >= 2 and (source, target) not in direct:
                        inferred.setdefault(
                            (source, target),
                            Inference(
                                conclusion=Atom.link(relation, source, target),
                                premises=next_path,
                                evidence_ids=tuple(
                                    evidence_id
                                    for premise in next_path
                                    for evidence_id in self.evidence_ids_for(premise)
                                ),
                            ),
                        )
                        if len(inferred) >= max_derived:
                            ordered = sorted(inferred, key=lambda pair: (_atom_sort_key(pair[0]), _atom_sort_key(pair[1])))
                            return tuple(inferred[key] for key in ordered)
                    # A first visit is the deterministic shortest path to this
                    # node. Re-enqueuing alternate paths adds exponential work
                    # without creating a new source/target conclusion.
                    if target not in reached:
                        reached.add(target)
                        queue.append((target, next_path, path_nodes | {target}))

        ordered = sorted(inferred, key=lambda pair: (_atom_sort_key(pair[0]), _atom_sort_key(pair[1])))
        return tuple(inferred[key] for key in ordered)

    def rewrite(self, rule: Rule, limit: int = 1000, max_depth: int = 64) -> Tuple[Atom, ...]:
        """Return deterministic, read-only, depth-bounded rewrites."""
        if not isinstance(rule, Rule):
            raise TypeError("rewrite requires a Rule")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("Rewrite limit must be a positive integer")
        if not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth < 0:
            raise ValueError("Rewrite depth must be a non-negative integer")
        results: list[Atom] = []
        seen: set[Atom] = set()
        for atom in self.atoms():
            rewritten, changed = rule.rewrite_expression(atom, max_depth=max_depth)
            if changed and rewritten not in seen:
                seen.add(rewritten)
                results.append(rewritten)
                if len(results) >= limit:
                    break
        return tuple(results)

    def infer_forward(
        self,
        rules: Iterable[Rule],
        max_rounds: int = 8,
        max_derived: int = 1000,
        max_work: int = _MAX_INFERENCE_WORK,
    ) -> Tuple[Inference, ...]:
        """Derive new facts through bounded forward chaining without storing them."""
        if not isinstance(max_rounds, int) or isinstance(max_rounds, bool) or max_rounds < 1:
            raise ValueError("Forward-chaining rounds must be a positive integer")
        if not isinstance(max_derived, int) or isinstance(max_derived, bool) or max_derived < 1:
            raise ValueError("Forward-chaining result limit must be a positive integer")
        if not isinstance(max_work, int) or isinstance(max_work, bool) or max_work < 1:
            raise ValueError("Forward-chaining work budget must be a positive integer")
        rule_list = tuple(rules)
        if any(not isinstance(rule, Rule) for rule in rule_list):
            raise TypeError("Forward chaining requires Rule objects")

        known = set(self.atoms())
        proof_by_atom: Dict[Atom, Inference] = {}
        derived: Dict[Atom, Inference] = {}
        work = 0
        for _ in range(max_rounds):
            additions: list[Tuple[Atom, Inference]] = []
            snapshot = tuple(sorted((fact for fact in known if self._available_fact(fact) or fact in derived), key=_atom_sort_key))
            for rule in rule_list:
                for fact in snapshot:
                    work += 1
                    if work > max_work:
                        return tuple(derived[key] for key in sorted(derived, key=_atom_sort_key))
                    conclusion = rule.apply(fact)
                    if conclusion is None or conclusion in known or conclusion in derived:
                        continue
                    supporting = () if fact not in proof_by_atom else (proof_by_atom[fact],)
                    evidence_ids = self.evidence_ids_for(fact)
                    if supporting:
                        evidence_ids += supporting[0].evidence_ids
                    additions.append((
                        conclusion,
                        Inference(
                            conclusion=conclusion,
                            premises=(fact,),
                            rule=rule.name,
                            supporting=supporting,
                            evidence_ids=tuple(dict.fromkeys(evidence_ids)),
                        ),
                    ))
                    if len(derived) + len(additions) >= max_derived:
                        break
                if len(derived) + len(additions) >= max_derived:
                    break
            if not additions:
                break
            for conclusion, proof in additions:
                if conclusion in known or conclusion in derived:
                    continue
                derived[conclusion] = proof
                proof_by_atom[conclusion] = proof
                known.add(conclusion)
                if len(derived) >= max_derived:
                    break
            if len(derived) >= max_derived:
                break

        return tuple(derived[key] for key in sorted(derived, key=_atom_sort_key))

    def infer_backward(
        self,
        goal: Atom,
        rules: Iterable[Rule],
        max_depth: int = 8,
        max_derived: int = 1000,
        max_work: int = _MAX_INFERENCE_WORK,
    ) -> Tuple[Inference, ...]:
        """Prove a grounded goal from stored facts using bounded rule chains.

        Rules are interpreted as ``pattern -> replacement`` implications for
        this method. The search works backward from the requested replacement,
        then recursively proves the matching pattern. Conclusions are returned
        as read-only Inference objects and are never added to the space.
        """
        if not isinstance(goal, Atom) or _contains_var(goal):
            raise TypeError("Backward-chaining goals must be grounded Atom objects")
        if not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth < 1:
            raise ValueError("Backward-chaining depth must be a positive integer")
        if not isinstance(max_derived, int) or isinstance(max_derived, bool) or max_derived < 1:
            raise ValueError("Backward-chaining result limit must be a positive integer")
        if not isinstance(max_work, int) or isinstance(max_work, bool) or max_work < 1:
            raise ValueError("Backward-chaining work budget must be a positive integer")
        rule_list = tuple(rules)
        if any(not isinstance(rule, Rule) for rule in rule_list):
            raise TypeError("Backward chaining requires Rule objects")

        proofs: Dict[Atom, Inference] = {}
        active: set[Atom] = set()
        work = 0

        def prove(target: Atom, depth: int) -> Optional[Inference]:
            nonlocal work
            if target in proofs:
                return proofs[target]
            if depth > max_depth or target in active:
                return None
            active.add(target)
            try:
                for rule in rule_list:
                    work += 1
                    if work > max_work:
                        return None
                    bindings = _match(rule.replacement, target, {})
                    if bindings is None:
                        continue
                    try:
                        premise = _substitute(rule.pattern, bindings)
                    except ValueError:
                        continue
                    if _contains_var(premise):
                        continue
                    supporting: Tuple[Inference, ...] = ()
                    if not self._available_fact(premise):
                        prior = prove(premise, depth + 1)
                        if prior is None:
                            continue
                        supporting = (prior,)
                    proof = Inference(
                        conclusion=target,
                        premises=(premise,),
                        rule=rule.name,
                        supporting=supporting,
                        evidence_ids=tuple(dict.fromkeys(
                            self.evidence_ids_for(premise)
                            + (supporting[0].evidence_ids if supporting else ())
                        )),
                    )
                    proofs[target] = proof
                    return proof
                return None
            finally:
                active.remove(target)

        result = prove(goal, 1)
        return () if result is None else (result,)

    def save(self, path: Union[str, os.PathLike[str]]) -> None:
        """Atomically save the space as UTF-8 JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": _SCHEMA_VERSION, "name": self.name,
                   "atoms": [atom.to_dict() for atom in self.atoms()],
                   "transitive_relations": list(self.transitive_relations),
                   "evidence": [
                       {"atom": atom.to_dict(), "records": [item.to_dict() for item in self.evidence_for(atom)]}
                       for atom in sorted(self._evidence, key=_atom_sort_key)
                   ]}
        fd, temporary = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    @classmethod
    def load(cls, path: Union[str, os.PathLike[str]]) -> "Space":
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict) or payload.get("schema_version") != _SCHEMA_VERSION:
            raise ValueError("Unsupported or malformed My'ndSpace save file")
        name, records = payload.get("name"), payload.get("atoms")
        if not isinstance(name, str) or not isinstance(records, list):
            raise ValueError("Malformed My'ndSpace save file")
        relations = payload.get("transitive_relations", [])
        if not isinstance(relations, list) or not all(isinstance(item, str) for item in relations):
            raise ValueError("Malformed transitive relation declarations")
        if len(records) > _MAX_ATOMS:
            raise ValueError("Save file exceeds atom limit")
        result = cls(name, transitive_relations=relations)
        for record in records:
            result.add(Atom.from_dict(record))
        evidence_records = payload.get("evidence", [])
        if not isinstance(evidence_records, list):
            raise ValueError("Malformed evidence collection")
        for record in evidence_records:
            if not isinstance(record, dict) or set(record) != {"atom", "records"}:
                raise ValueError("Malformed evidence collection")
            atom = Atom.from_dict(record["atom"])
            items = record["records"]
            if not isinstance(items, list):
                raise ValueError("Malformed evidence records")
            for item in items:
                result.record(atom, Evidence.from_dict(item))
        return result


class CommonSenseAdapter:
    """Small optional read-only boundary for ALL MY'ND or another caller.

    The adapter exposes consultation and explicitly declared transitive
    reasoning without importing or modifying ALL MY'ND state.
    """

    def __init__(self, space: Space) -> None:
        if not isinstance(space, Space):
            raise TypeError("CommonSenseAdapter requires a Space")
        self.space = space

    def consult(self, pattern: Pattern, limit: int = 1000) -> Tuple[Binding, ...]:
        return tuple(self.space.query(pattern, limit=limit))

    def consult_with_evidence(
        self, pattern: Pattern, limit: int = 1000
    ) -> Tuple[Consultation, ...]:
        """Return matching claims with status and supporting evidence."""
        if not isinstance(pattern, (Atom, Var)):
            raise TypeError("Consultation pattern must be an Atom or Var")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("Consultation limit must be a positive integer")
        results: list[Consultation] = []
        for atom in self.space.atoms():
            bindings = _match(pattern, atom, {})
            if bindings is None:
                continue
            results.append(Consultation(
                atom=atom,
                bindings=bindings,
                status=self.space.epistemic_status(atom),
                evidence=self.space.evidence_for(atom),
            ))
            if len(results) >= limit:
                break
        return tuple(results)

    def status(self, atom: Atom) -> str:
        return self.space.epistemic_status(atom)

    def evidence_for(self, atom: Atom) -> Tuple[Evidence, ...]:
        return self.space.evidence_for(atom)

    def consult_hypotheses(self, hypotheses: HypothesisSet) -> HypothesisConsultation:
        """Expose alternatives without reweighting or collapsing them."""
        if not isinstance(hypotheses, HypothesisSet):
            raise TypeError("Hypothesis consultation requires a HypothesisSet")
        return HypothesisConsultation(
            hypotheses=hypotheses.hypotheses(),
            entropy=hypotheses.entropy(),
            provenance=hypotheses.provenance(),
        )

    def reason_transitively(
        self,
        relation: str,
        max_depth: int = 8,
        max_derived: int = 1000,
        max_work: int = _MAX_INFERENCE_WORK,
    ) -> Tuple[Inference, ...]:
        return self.space.infer_transitive(
            relation,
            max_depth=max_depth,
            max_derived=max_derived,
            max_work=max_work,
        )


def _contains_var(atom: Atom) -> bool:
    return any(isinstance(child, Var) or _contains_var(child) for child in atom.children)


def _substitute(value: Pattern, bindings: Binding) -> Atom:
    """Instantiate a rule replacement without executing arbitrary code."""
    if isinstance(value, Var):
        bound = bindings.get(value.name)
        if bound is None:
            raise ValueError(f"Rule replacement uses unbound variable: {value.name}")
        return bound
    if not isinstance(value, Atom):
        raise TypeError("Expressions must contain only Atom and Var objects")
    return Atom(value.type, value.name, tuple(_substitute(child, bindings) for child in value.children))


def _atom_sort_key(atom: Atom) -> tuple:
    return (atom.type, atom.name, tuple(_atom_sort_key(child) for child in atom.children))


def _display(value: Atom) -> str:
    if not value.children:
        return f"({value.type} {value.name})"
    return "(" + " ".join([value.type, value.name] + [_display(x) for x in value.children]) + ")"


class MyndSpaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.space = Space("benchmark", transitive_relations=("builds",))
        rowan = Atom.concept("Rowan")
        windlings = Atom.concept("Windlings")
        robots = Atom.concept("Robots")
        self.space.add(Atom.link("builds", rowan, windlings))
        self.space.add(Atom.link("builds", windlings, robots))

    def test_hypothesis_set_normalizes_and_preserves_alternatives(self) -> None:
        hypotheses = HypothesisSet((
            Hypothesis("awake", Atom.concept("awake"), 3),
            Hypothesis("asleep", Atom.concept("asleep"), 1),
        ))
        self.assertEqual([item.hypothesis_id for item in hypotheses.hypotheses()], ["asleep", "awake"])
        self.assertAlmostEqual(sum(item.weight for item in hypotheses.hypotheses()), 1.0)
        self.assertGreater(hypotheses.entropy(), 0.0)

    def test_hypothesis_evidence_reweights_without_automatic_collapse(self) -> None:
        hypotheses = HypothesisSet((
            Hypothesis("one", Atom.concept("one"), 1),
            Hypothesis("two", Atom.concept("two"), 1),
        ))
        hypotheses.reweight({"one": 0.1, "two": 0.9})
        self.assertEqual(len(hypotheses.hypotheses()), 2)
        self.assertEqual(hypotheses.collapse().hypothesis_id, "two")

    def test_hypothesis_serialization_round_trips_and_ties_are_deterministic(self) -> None:
        hypotheses = HypothesisSet((
            Hypothesis("zeta", Atom.concept("zeta"), 1),
            Hypothesis("alpha", Atom.concept("alpha"), 1),
        ))
        restored = HypothesisSet.from_dict(hypotheses.to_dict())
        self.assertEqual(restored.hypotheses(), hypotheses.hypotheses())
        self.assertEqual(restored.collapse().hypothesis_id, "alpha")
        with self.assertRaises(ValueError):
            Hypothesis.from_dict({"hypothesis_id": "bad"})

    def test_hypothesis_reweighting_uses_explicit_evidence_assignments(self) -> None:
        hypotheses = HypothesisSet((
            Hypothesis("one", Atom.concept("one"), 1),
            Hypothesis("two", Atom.concept("two"), 1),
        ))
        hypotheses.reweight_from_evidence({
            "one": (Evidence("supports-one", "test", confidence=0.9),),
            "two": (Evidence("opposes-two", "test", confidence=0.9, supports=False),),
        })
        self.assertEqual(hypotheses.collapse().hypothesis_id, "one")
        self.assertEqual(len(hypotheses.hypotheses()), 2)
        self.assertEqual(hypotheses.evidence_ids_for("one"), ("supports-one",))
        self.assertEqual(hypotheses.evidence_ids_for("two"), ("opposes-two",))

    def test_hypothesis_evidence_requires_explicit_valid_assignments(self) -> None:
        hypotheses = HypothesisSet((Hypothesis("one", Atom.concept("one"), 1),))
        with self.assertRaises(TypeError):
            hypotheses.reweight_from_evidence({"one": ("not evidence",)})

    def test_withdrawn_evidence_no_longer_changes_weights_but_stays_provenance(self) -> None:
        hypotheses = HypothesisSet((
            Hypothesis("one", Atom.concept("one"), 1),
            Hypothesis("two", Atom.concept("two"), 1),
        ))
        active = Evidence("temporary", "test", confidence=0.9)
        hypotheses.reweight_from_evidence({"one": (active,)})
        weighted = {item.hypothesis_id: item.weight for item in hypotheses.hypotheses()}
        withdrawn = Evidence("temporary", "test", confidence=0.9, withdrawn=True)
        hypotheses.reweight_from_evidence({"one": (withdrawn,)})
        restored = {item.hypothesis_id: item.weight for item in hypotheses.hypotheses()}
        self.assertNotAlmostEqual(weighted["one"], weighted["two"])
        self.assertAlmostEqual(restored["one"], restored["two"])
        self.assertEqual(hypotheses.evidence_ids_for("one"), ("temporary",))

    def test_withdrawn_hypothesis_evidence_survives_serialization(self) -> None:
        hypotheses = HypothesisSet((Hypothesis("one", Atom.concept("one"), 1),))
        withdrawn = Evidence("old", "test", confidence=0.7, withdrawn=True)
        hypotheses.reweight_from_evidence({"one": (withdrawn,)})
        restored = HypothesisSet.from_dict(hypotheses.to_dict())
        self.assertEqual(restored.evidence_ids_for("one"), ("old",))
        self.assertEqual(restored.hypotheses(), hypotheses.hypotheses())

    def test_contradictory_evidence_is_retained_as_a_disputed_signal(self) -> None:
        hypotheses = HypothesisSet((
            Hypothesis("one", Atom.concept("one"), 1),
            Hypothesis("two", Atom.concept("two"), 1),
        ))
        hypotheses.reweight_from_evidence({
            "one": (
                Evidence("support", "source-a", confidence=0.8, supports=True),
                Evidence("opposition", "source-b", confidence=0.8, supports=False),
            ),
        })
        self.assertEqual(
            hypotheses.evidence_ids_for("one"),
            ("support", "opposition"),
        )
        self.assertEqual(len(hypotheses.hypotheses()), 2)

    def test_hypothesis_collapse_is_explicit_and_empty_sets_are_safe(self) -> None:
        with self.assertRaises(ValueError):
            HypothesisSet().collapse()
        with self.assertRaises(ValueError):
            HypothesisSet((Hypothesis("only", Atom.concept("only"), 0),))
        with self.assertRaises(ValueError):
            HypothesisSet((Hypothesis("one", Atom.concept("one"), 1),)).reweight({"one": 0})

    def test_reasoning_pipeline_preserves_explicit_stage_order(self) -> None:
        rule = Rule(
            Atom.link("builds", Var("x"), Var("y")),
            Atom.link("creates", Var("x"), Var("y")),
            name="builds-implies-creates",
        )
        hypotheses = HypothesisSet((
            Hypothesis("one", Atom.concept("one"), 1),
            Hypothesis("two", Atom.concept("two"), 1),
        ))
        before = self.space.atoms()
        result = ReasoningPipeline(self.space).run(
            pattern=Atom.link("builds", Var("x"), Var("y")),
            relation="builds",
            rules=(rule,),
            hypotheses=hypotheses,
        )
        self.assertEqual([stage.name for stage in result.stages], ["lookup", "transitive", "rules", "hypotheses"])
        self.assertEqual(len(result.stage("lookup").results), 2)
        self.assertEqual(len(result.stage("transitive").results), 1)
        self.assertEqual(len(result.stage("rules").results), 2)
        self.assertEqual(self.space.atoms(), before)
        self.assertEqual(len(hypotheses.hypotheses()), 2)

    def test_reasoning_pipeline_rejects_invalid_inputs(self) -> None:
        pipeline = ReasoningPipeline(self.space)
        with self.assertRaises(ValueError):
            pipeline.run(limit=0)
        with self.assertRaises(TypeError):
            pipeline.run(pattern="not an atom")

    def test_exact_query(self) -> None:
        rowan = Atom.concept("Rowan")
        windlings = Atom.concept("Windlings")
        self.assertEqual(self.space.query(Atom.link("builds", rowan, windlings)), [{}])

    def test_variable_query(self) -> None:
        matches = self.space.query(Atom.link("builds", Var("builder"), Var("creation")))
        self.assertEqual(len(matches), 2)
        self.assertEqual({m["builder"].name for m in matches}, {"Rowan", "Windlings"})

    def test_repeated_variable_must_match_same_atom(self) -> None:
        self.space.add(Atom.link("knows", Atom.concept("Mira"), Atom.concept("Mira")))
        self.assertEqual(len(self.space.query(Atom.link("knows", Var("x"), Var("x")))), 1)

    def test_duplicate_and_remove(self) -> None:
        fact = Atom.link("builds", Atom.concept("Rowan"), Atom.concept("Windlings"))
        self.assertFalse(self.space.add(fact))
        self.assertTrue(self.space.remove(fact))
        self.assertFalse(self.space.contains(fact))

    def test_save_reload(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "knowledge.json"
            self.space.save(path)
            restored = Space.load(path)
            self.assertEqual(restored.name, self.space.name)
            self.assertEqual(restored.atoms(), self.space.atoms())

    def test_reject_malformed_record(self) -> None:
        with self.assertRaises(ValueError):
            Atom.from_dict({"type": "Concept", "name": "broken", "children": "not-a-list"})

    def test_basic_transitive_inference(self) -> None:
        expected = Atom.link("builds", Atom.concept("Rowan"), Atom.concept("Robots"))
        self.assertEqual([item.conclusion for item in self.space.infer_transitive("builds")], [expected])

    def test_inference_has_correct_proof_and_explanation(self) -> None:
        result = self.space.infer_transitive("builds")[0]
        self.assertEqual(len(result.premises), 2)
        explanation = result.explain()
        self.assertIn("Rowan", explanation)
        self.assertIn("Windlings", explanation)
        self.assertIn("Robots", explanation)
        self.assertIn("transitive-chain", explanation)

    def test_inference_does_not_mutate_stored_facts(self) -> None:
        before = self.space.atoms()
        self.space.infer_transitive("builds")
        self.assertEqual(self.space.atoms(), before)
        self.assertEqual(len(self.space), 2)

    def test_duplicate_conclusions_are_removed(self) -> None:
        space = Space()
        a, b, c = (Atom.concept(name) for name in ("A", "B", "C"))
        space.add(Atom.link("rel", a, b))
        space.add(Atom.link("rel", b, c))
        space.add(Atom.link("rel", a, c))
        self.assertEqual(len(space.infer_transitive("rel")), 0)

    def test_cycles_terminate_safely(self) -> None:
        space = Space(transitive_relations=("rel",))
        a, b, c = (Atom.concept(name) for name in ("A", "B", "C"))
        for left, right in ((a, b), (b, c), (c, a)):
            space.add(Atom.link("rel", left, right))
        results = space.infer_transitive("rel", max_depth=8)
        self.assertTrue(all(item.conclusion.children[0] != item.conclusion.children[1] for item in results))

    def test_maximum_depth_is_respected(self) -> None:
        space = Space(transitive_relations=("rel",))
        a, b, c, d = (Atom.concept(name) for name in ("A", "B", "C", "D"))
        for left, right in ((a, b), (b, c), (c, d)):
            space.add(Atom.link("rel", left, right))
        results = space.infer_transitive("rel", max_depth=2)
        self.assertIn(Atom.link("rel", a, c), [item.conclusion for item in results])
        self.assertNotIn(Atom.link("rel", a, d), [item.conclusion for item in results])

    def test_maximum_result_count_is_respected(self) -> None:
        self.assertLessEqual(len(self.space.infer_transitive("builds", max_derived=1)), 1)

    def test_dense_graph_respects_work_budget(self) -> None:
        nodes = [Atom.concept(f"N{i}") for i in range(12)]
        space = Space("dense", transitive_relations=("rel",))
        for left in nodes:
            for right in nodes:
                if left != right:
                    space.add(Atom.link("rel", left, right))
        results = space.infer_transitive("rel", max_depth=8, max_work=100)
        self.assertIsInstance(results, tuple)
        with self.assertRaises(ValueError):
            space.infer_transitive("rel", max_work=0)

    def test_visited_paths_preserve_branching_conclusions_and_proofs(self) -> None:
        space = Space("branching", transitive_relations=("rel",))
        a, b, c, d, e = (Atom.concept(name) for name in ("A", "B", "C", "D", "E"))
        for left, right in ((a, b), (a, c), (b, d), (c, d), (d, e)):
            space.add(Atom.link("rel", left, right))

        results = space.infer_transitive("rel")
        conclusions = {item.conclusion for item in results}
        self.assertEqual(
            conclusions,
            {
                Atom.link("rel", a, d),
                Atom.link("rel", a, e),
                Atom.link("rel", b, e),
                Atom.link("rel", c, e),
            },
        )
        for result in results:
            self.assertEqual(result.premises[0].children[0], result.conclusion.children[0])
            self.assertEqual(result.premises[-1].children[1], result.conclusion.children[1])
            self.assertGreaterEqual(len(result.premises), 2)

    def test_visited_paths_do_not_cross_cycles_or_change_depth_behavior(self) -> None:
        space = Space("cyclic-branching", transitive_relations=("rel",))
        a, b, c, d = (Atom.concept(name) for name in ("A", "B", "C", "D"))
        for left, right in ((a, b), (b, c), (c, a), (b, d)):
            space.add(Atom.link("rel", left, right))
        results = space.infer_transitive("rel", max_depth=3)
        conclusions = {item.conclusion for item in results}
        self.assertIn(Atom.link("rel", a, d), conclusions)
        self.assertNotIn(Atom.link("rel", a, a), conclusions)

    def test_relation_names_are_never_mixed(self) -> None:
        self.space.add(Atom.link("knows", Atom.concept("Windlings"), Atom.concept("Robots")))
        self.assertEqual(self.space.infer_transitive("builds")[0].conclusion.name, "builds")
        self.assertEqual(self.space.infer_transitive("knows"), ())

    def test_undeclared_relations_are_not_chained(self) -> None:
        space = Space()
        a, b, c = (Atom.concept(name) for name in ("A", "B", "C"))
        space.add(Atom.link("knows", a, b))
        space.add(Atom.link("knows", b, c))
        self.assertEqual(space.infer_transitive("knows"), ())
        space.declare_transitive("knows")
        self.assertEqual(len(space.infer_transitive("knows")), 1)

    def test_empty_knowledge_base_returns_no_conclusions(self) -> None:
        self.assertEqual(Space().infer_transitive("builds"), ())

    def test_save_reload_compatibility_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "knowledge.json"
            self.space.save(path)
            restored = Space.load(path)
            self.assertEqual(restored.atoms(), self.space.atoms())
            self.assertEqual(restored.transitive_relations, ("builds",))
            self.assertEqual(restored.infer_transitive("builds"), self.space.infer_transitive("builds"))

    def test_old_save_without_declarations_remains_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.json"
            path.write_text(json.dumps({
                "schema_version": 1,
                "name": "legacy",
                "atoms": [atom.to_dict() for atom in self.space.atoms()],
            }), encoding="utf-8")
            restored = Space.load(path)
            self.assertEqual(restored.transitive_relations, ())
            self.assertEqual(restored.infer_transitive("builds"), ())

    def test_rule_rewrites_nested_expression_without_mutating_space(self) -> None:
        pattern = Atom.link("builds", Var("builder"), Var("creation"))
        replacement = Atom.link("creates", Var("builder"), Var("creation"))
        rule = Rule(pattern, replacement, name="builds-is-creates")
        before = self.space.atoms()
        rewritten = self.space.rewrite(rule)
        expected = {
            Atom.link("creates", Atom.concept("Rowan"), Atom.concept("Windlings")),
            Atom.link("creates", Atom.concept("Windlings"), Atom.concept("Robots")),
        }
        self.assertEqual(set(rewritten), expected)
        self.assertEqual(self.space.atoms(), before)

    def test_rule_rewrite_supports_nested_patterns(self) -> None:
        nested = Atom("Observation", "event", (Atom.link("builds", Atom.concept("Rowan"), Atom.concept("Windlings")),))
        space = Space()
        space.add(nested)
        rule = Rule(
            Atom("Observation", "event", (Atom.link("builds", Var("x"), Var("y")),)),
            Atom.link("seen", Var("x"), Var("y")),
        )
        self.assertEqual(
            space.rewrite(rule),
            (Atom.link("seen", Atom.concept("Rowan"), Atom.concept("Windlings")),),
        )

    def test_rule_rewrites_inner_expression_and_preserves_outer_structure(self) -> None:
        space = Space()
        space.add(Atom("Observation", "event", (
            Atom.link("builds", Atom.concept("Rowan"), Atom.concept("Windlings")),
        )))
        rule = Rule(
            Atom.link("builds", Var("x"), Var("y")),
            Atom.link("creates", Var("x"), Var("y")),
        )
        expected = Atom("Observation", "event", (
            Atom.link("creates", Atom.concept("Rowan"), Atom.concept("Windlings")),
        ))
        self.assertEqual(space.rewrite(rule), (expected,))

    def test_rule_rejects_unbound_replacement_variable(self) -> None:
        rule = Rule(Atom.link("builds", Var("x"), Var("y")), Var("missing"))
        with self.assertRaises(ValueError):
            rule.apply(Atom.link("builds", Atom.concept("A"), Atom.concept("B")))

    def test_rule_repeated_variable_rejects_different_values(self) -> None:
        rule = Rule(Atom.link("same", Var("x"), Var("x")), Atom.concept("matched"))
        self.assertIsNone(rule.apply(Atom.link("same", Atom.concept("A"), Atom.concept("B"))))
        self.assertEqual(
            rule.apply(Atom.link("same", Atom.concept("A"), Atom.concept("A"))),
            Atom.concept("matched"),
        )

    def test_competing_rules_are_explicit_and_independent(self) -> None:
        first = Rule(Atom.link("builds", Var("x"), Var("y")), Atom.link("first", Var("x"), Var("y")))
        second = Rule(Atom.link("builds", Var("x"), Var("y")), Atom.link("second", Var("x"), Var("y")))
        self.assertNotEqual(self.space.rewrite(first), self.space.rewrite(second))

    def test_facts_persist_and_rules_are_reusable_after_reload(self) -> None:
        rule = Rule(Atom.link("builds", Var("x"), Var("y")), Atom.link("creates", Var("x"), Var("y")))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "knowledge.json"
            self.space.save(path)
            restored = Space.load(path)
            self.assertEqual(restored.atoms(), self.space.atoms())
            self.assertEqual(restored.rewrite(rule), self.space.rewrite(rule))

    def test_rule_rewrite_respects_result_limit_and_empty_match(self) -> None:
        rule = Rule(Atom.link("knows", Var("x"), Var("y")), Atom.concept("matched"))
        self.assertEqual(self.space.rewrite(rule), ())
        with self.assertRaises(ValueError):
            self.space.rewrite(rule, limit=0)

    def test_nested_rewrite_respects_maximum_depth(self) -> None:
        space = Space()
        nested = Atom("Outer", "wrapper", (Atom.link("builds", Atom.concept("A"), Atom.concept("B")),))
        space.add(nested)
        rule = Rule(Atom.link("builds", Var("x"), Var("y")), Atom.link("creates", Var("x"), Var("y")))
        self.assertEqual(space.rewrite(rule, max_depth=0), ())
        self.assertEqual(len(space.rewrite(rule, max_depth=1)), 1)
        with self.assertRaises(ValueError):
            space.rewrite(rule, max_depth=-1)

    def test_forward_chaining_derives_and_explains_multiple_rounds(self) -> None:
        creates = Rule(Atom.link("builds", Var("x"), Var("y")), Atom.link("creates", Var("x"), Var("y")), name="builds-implies-creates")
        knows = Rule(Atom.link("creates", Var("x"), Var("y")), Atom.link("knows", Var("x"), Var("y")), name="creates-implies-knows")
        results = self.space.infer_forward((creates, knows), max_rounds=2)
        conclusions = {item.conclusion for item in results}
        expected = {
            Atom.link("creates", Atom.concept("Rowan"), Atom.concept("Windlings")),
            Atom.link("creates", Atom.concept("Windlings"), Atom.concept("Robots")),
            Atom.link("knows", Atom.concept("Rowan"), Atom.concept("Windlings")),
            Atom.link("knows", Atom.concept("Windlings"), Atom.concept("Robots")),
        }
        self.assertEqual(conclusions, expected)
        chained = next(item for item in results if item.conclusion == Atom.link("knows", Atom.concept("Rowan"), Atom.concept("Windlings")))
        self.assertEqual(len(chained.supporting), 1)
        self.assertIn("builds-implies-creates", chained.explain())
        self.assertIn("creates-implies-knows", chained.explain())

    def test_forward_chaining_is_read_only_and_bounded(self) -> None:
        rule = Rule(Atom.link("builds", Var("x"), Var("y")), Atom.link("creates", Var("x"), Var("y")))
        before = self.space.atoms()
        self.assertLessEqual(len(self.space.infer_forward((rule,), max_derived=1)), 1)
        self.assertEqual(self.space.atoms(), before)
        with self.assertRaises(ValueError):
            self.space.infer_forward((rule,), max_rounds=0)
        with self.assertRaises(ValueError):
            self.space.infer_forward((rule,), max_work=0)

    def test_forward_chaining_respects_work_budget_on_dense_rules(self) -> None:
        rules = tuple(
            Rule(
                Atom.link("builds", Var("x"), Var("y")),
                Atom.link(f"derived_{index}", Var("x"), Var("y")),
            )
            for index in range(100)
        )
        results = self.space.infer_forward(rules, max_work=3)
        self.assertLessEqual(len(results), 2)

    def test_forward_chaining_rejects_non_rules(self) -> None:
        with self.assertRaises(TypeError):
            self.space.infer_forward(("not a rule",))

    def test_backward_chaining_proves_focused_goal_with_trace(self) -> None:
        creates = Rule(
            Atom.link("builds", Var("x"), Var("y")),
            Atom.link("creates", Var("x"), Var("y")),
            name="builds-implies-creates",
        )
        knows = Rule(
            Atom.link("creates", Var("x"), Var("y")),
            Atom.link("knows", Var("x"), Var("y")),
            name="creates-implies-knows",
        )
        goal = Atom.link("knows", Atom.concept("Rowan"), Atom.concept("Windlings"))
        results = self.space.infer_backward(goal, (creates, knows))
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].conclusion, goal)
        self.assertEqual(
            results[0].premises,
            (Atom.link("creates", Atom.concept("Rowan"), Atom.concept("Windlings")),),
        )
        explanation = results[0].explain()
        self.assertIn("creates-implies-knows", explanation)
        self.assertIn("builds-implies-creates", explanation)

    def test_backward_chaining_is_bounded_and_read_only(self) -> None:
        rule = Rule(
            Atom.link("builds", Var("x"), Var("y")),
            Atom.link("creates", Var("x"), Var("y")),
            name="builds-implies-creates",
        )
        goal = Atom.link("creates", Atom.concept("Rowan"), Atom.concept("Windlings"))
        before = self.space.atoms()
        self.assertEqual(len(self.space.infer_backward(goal, (rule,), max_derived=1)), 1)
        self.assertEqual(self.space.atoms(), before)
        with self.assertRaises(ValueError):
            self.space.infer_backward(goal, (rule,), max_depth=0)
        with self.assertRaises(ValueError):
            self.space.infer_backward(goal, (rule,), max_work=0)
        with self.assertRaises(TypeError):
            self.space.infer_backward(Var("goal"), (rule,))

    def test_backward_chaining_respects_work_budget_on_dense_rules(self) -> None:
        rules = tuple(
            Rule(
                Atom.link(f"premise_{index}", Var("x"), Var("y")),
                Atom.link("goal", Var("x"), Var("y")),
            )
            for index in range(100)
        )
        goal = Atom.link("goal", Atom.concept("Rowan"), Atom.concept("Windlings"))
        self.assertEqual(self.space.infer_backward(goal, rules, max_work=3), ())

    def test_backward_chaining_returns_no_proof_for_unknown_goal(self) -> None:
        goal = Atom.link("knows", Atom.concept("Rowan"), Atom.concept("Zed"))
        self.assertEqual(self.space.infer_backward(goal, ()), ())

    def test_adapter_is_read_only_and_returns_provenance(self) -> None:
        adapter = CommonSenseAdapter(self.space)
        before = self.space.atoms()
        results = adapter.reason_transitively("builds")
        self.assertEqual(len(results), 1)
        self.assertIn("builds", results[0].explain())
        self.assertEqual(adapter.reason_transitively("builds", max_work=1), ())
        self.assertEqual(adapter.consult(Atom.link("builds", Var("x"), Var("y"))), ({
            "x": Atom.concept("Rowan"), "y": Atom.concept("Windlings")
        }, {"x": Atom.concept("Windlings"), "y": Atom.concept("Robots")}))
        self.assertEqual(self.space.atoms(), before)

    def test_evidence_status_distinguishes_unknown_and_dispute(self) -> None:
        claim = Atom.link("is", Atom.concept("Rowan"), Atom.concept("awake"))
        self.assertEqual(self.space.epistemic_status(claim), "not investigated")
        self.space.record(claim, Evidence("obs-1", "sensor", confidence=0.8))
        self.assertEqual(self.space.epistemic_status(claim), "established")
        self.space.record(claim, Evidence("obs-2", "report", supports=False, confidence=0.7))
        self.assertEqual(self.space.epistemic_status(claim), "disputed")
        self.space.retract_evidence("obs-2")
        self.assertEqual(self.space.epistemic_status(claim), "established")
        self.space.retract_evidence("obs-1")
        self.assertEqual(self.space.epistemic_status(claim), "unknown")

    def test_retracting_evidence_invalidates_inference(self) -> None:
        space = Space("evidence", transitive_relations=("part_of",))
        a, b, c = (Atom.concept(name) for name in ("A", "B", "C"))
        first = Atom.link("part_of", a, b)
        second = Atom.link("part_of", b, c)
        space.record(first, Evidence("part-1", "test"))
        space.record(second, Evidence("part-2", "test"))
        self.assertEqual(len(space.infer_transitive("part_of")), 1)
        space.retract_evidence("part-2")
        self.assertEqual(space.infer_transitive("part_of"), ())

    def test_inference_proof_carries_supporting_evidence_ids(self) -> None:
        space = Space("provenance", transitive_relations=("part_of",))
        a, b, c = (Atom.concept(name) for name in ("A", "B", "C"))
        space.record(Atom.link("part_of", a, b), Evidence("proof-1", "observation"))
        space.record(Atom.link("part_of", b, c), Evidence("proof-2", "document"))
        result = space.infer_transitive("part_of")[0]
        self.assertEqual(result.evidence_ids, ("proof-1", "proof-2"))
        self.assertIn("proof-1", result.explain())
        self.assertIn("proof-2", result.explain())

    def test_evidence_persists_and_rejects_duplicate_ids(self) -> None:
        claim = Atom.link("is", Atom.concept("Rowan"), Atom.concept("awake"))
        self.space.record(claim, Evidence("persist-1", "conversation", timestamp="2026-12-06T00:00:00Z"))
        with self.assertRaises(ValueError):
            self.space.record(claim, Evidence("persist-1", "duplicate"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.json"
            self.space.save(path)
            restored = Space.load(path)
            self.assertEqual(restored.evidence_for(claim), self.space.evidence_for(claim))
            self.assertEqual(restored.epistemic_status(claim), "established")

    def test_evidence_rejects_invalid_confidence(self) -> None:
        with self.assertRaises(ValueError):
            Evidence("bad", "test", confidence=1.1)
        with self.assertRaises(TypeError):
            Evidence("bad", "test", confidence=True)

    def test_adapter_exposes_evidence_without_mutating_space(self) -> None:
        claim = Atom.link("is", Atom.concept("Rowan"), Atom.concept("awake"))
        evidence = Evidence("adapter-1", "conversation", confidence=0.9)
        self.space.record(claim, evidence)
        adapter = CommonSenseAdapter(self.space)
        before = self.space.atoms()
        results = adapter.consult_with_evidence(claim)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].atom, claim)
        self.assertEqual(results[0].status, "established")
        self.assertEqual(results[0].evidence, (evidence,))
        self.assertEqual(adapter.status(claim), "established")
        self.assertEqual(adapter.evidence_for(claim), (evidence,))
        self.assertEqual(self.space.atoms(), before)

    def test_research_can_decline_without_creating_evidence(self) -> None:
        gate = ResearchGate()
        request = ResearchRequest("q-1", "What is Rowan building?")
        decision = gate.decide(request, "decline", "Not important right now")
        self.assertEqual(decision.action, "decline")
        with self.assertRaises(PermissionError):
            gate.submit(ResearchResult("r-1", "q-1", "manual", "2026-12-06", "Rowan builds Windlings."))

    def test_research_result_is_provisional_until_explicit_promotion(self) -> None:
        gate = ResearchGate()
        request = ResearchRequest("q-2", "What is Rowan building?", allow_network=False)
        gate.decide(request, "investigate", "Curiosity chose to look")
        result = gate.submit(ResearchResult(
            "r-2", "q-2", "manual", "2026-12-06T00:00:00Z",
            "Rowan builds Windlings.", source_uri="local://note", confidence=0.6,
        ))
        claim = Atom.link("builds", Atom.concept("Rowan"), Atom.concept("Windlings"))
        space = Space()
        self.assertEqual(space.epistemic_status(claim), "not investigated")
        provisional = gate.provisional_evidence(result.result_id)
        self.assertEqual(provisional.kind, "research")
        self.assertEqual(space.epistemic_status(claim), "not investigated")
        accepted = gate.promote(space, claim, result.result_id)
        self.assertEqual(accepted, provisional)
        self.assertEqual(space.epistemic_status(claim), "established")
        self.assertEqual(space.evidence_for(claim)[0].source, "manual:local://note")

    def test_research_result_can_enter_hypotheses_without_entering_space(self) -> None:
        gate = ResearchGate()
        request = ResearchRequest("q-3", "What is Rowan building?")
        gate.decide(request, "investigate")
        result = gate.submit(ResearchResult(
            "r-3", "q-3", "manual", "2026-12-07T00:00:00Z",
            "Rowan builds Windlings.", confidence=0.8,
        ))
        claim = Atom.link("builds", Atom.concept("Rowan"), Atom.concept("Windlings"))
        hypotheses = HypothesisSet((
            Hypothesis("unknown", Atom.concept("unknown"), 1),
        ))
        space = Space()
        evidence = gate.apply_to_hypotheses(hypotheses, result.result_id, "rowan-builds-windlings", claim)
        self.assertEqual(evidence.evidence_id, "research:r-3")
        self.assertEqual(space.atoms(), ())
        self.assertEqual(hypotheses.evidence_ids_for("rowan-builds-windlings"), ("research:r-3",))
        self.assertEqual(len(hypotheses.hypotheses()), 2)

    def test_declined_research_cannot_enter_hypotheses(self) -> None:
        gate = ResearchGate()
        request = ResearchRequest("q-4", "Anything?")
        gate.decide(request, "decline")
        hypotheses = HypothesisSet((Hypothesis("unknown", Atom.concept("unknown"), 1),))
        with self.assertRaises(PermissionError):
            gate.submit(ResearchResult("r-4", "q-4", "manual", "2026-12-07", "No."))


def self_test() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(MyndSpaceTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def demo() -> None:
    space = Space("Rowan's world", transitive_relations=("builds",))
    rowan, windlings, robots = (Atom.concept(x) for x in ("Rowan", "Windlings", "Robots"))
    space.add(Atom.link("builds", rowan, windlings))
    space.add(Atom.link("builds", windlings, robots))
    print("Stored knowledge:")
    for atom in space.atoms():
        print(" ", _display(atom))
    print("\nWho builds what?")
    for match in space.query(Atom.link("builds", Var("builder"), Var("creation"))):
        print(f"  {match['builder'].name} -> {match['creation'].name}")
    print("\nDerived conclusions (inferred, not stored):")
    for inference in space.infer_transitive("builds"):
        print(" ", inference.explain())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Common Sense 0.5.0")
    parser.add_argument("--self-test", action="store_true", help="run built-in tests")
    parser.add_argument("--demo", action="store_true", help="run the small knowledge demo")
    args = parser.parse_args()
    if args.self_test:
        raise SystemExit(self_test())
    demo()
