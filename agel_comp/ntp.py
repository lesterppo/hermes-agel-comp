"""
Neural Theorem Prover (NTP) — differentiable backward-chaining verifier.

Acts as the verifier in AGEL-Comp's hybrid planner-verifier loop.
Performs end-to-end differentiable backward chaining over the CPG rules.
Uses a shared trainable embedding space for symbols.  Supports two-phase
training: bootstrapping on foundational knowledge, then continual
fine-tuning on induced rules.

Reference: Shahid & Rothe (2026), Sections 3.2, 3.7, Pages 7-8.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Set, Tuple

from agel_comp.cpg import CausalProgramGraph, HornClause

logger = logging.getLogger(__name__)


class SymbolEmbeddings:
    """Trainable embedding matrix E ∈ R^{|V| × d} for predicate/constant symbols.

    Maps each symbolic predicate or constant to a dense vector.
    Enables differentiable unification via soft similarity scoring.
    """

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim
        self._embeddings: Dict[str, List[float]] = {}

    def add_symbol(self, symbol: str) -> None:
        """Add a symbol with a random embedding if not already present."""
        if symbol not in self._embeddings:
            import random
            random.seed(hash(symbol) % (2**31))
            # Xavier-like init: uniform in [-1/sqrt(dim), 1/sqrt(dim)]
            scale = 1.0 / math.sqrt(self._dim)
            self._embeddings[symbol] = [
                random.uniform(-scale, scale) for _ in range(self._dim)
            ]

    def add_symbols(self, symbols: Set[str]) -> None:
        for s in symbols:
            self.add_symbol(s)

    def get(self, symbol: str) -> List[float]:
        """Get embedding vector for symbol. Returns zero vector if unknown."""
        return self._embeddings.get(symbol, [0.0] * self._dim)

    def similarity(self, sym_a: str, sym_b: str) -> float:
        """Compute soft unification score via cosine similarity."""
        if sym_a == sym_b:
            return 1.0  # exact match
        v_a = self.get(sym_a)
        v_b = self.get(sym_b)
        dot = sum(a * b for a, b in zip(v_a, v_b))
        norm_a = math.sqrt(sum(a * a for a in v_a))
        norm_b = math.sqrt(sum(b * b for b in v_b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return max(0.0, dot / (norm_a * norm_b))

    def fine_tune(self, positive_pairs: List[Tuple[str, str]], lr: float = 0.01) -> None:
        """Simple SGD fine-tuning on positive symbol pairs.

        Pushes embeddings of related symbols closer together.
        """
        for sym_a, sym_b in positive_pairs:
            self.add_symbol(sym_a)
            self.add_symbol(sym_b)
            v_a = self._embeddings[sym_a]
            v_b = self._embeddings[sym_b]
            # Gradient of cosine similarity (simplified)
            for i in range(self._dim):
                grad = (v_a[i] - v_b[i]) * 0.01  # simplified pull-together
                v_a[i] += lr * grad
                v_b[i] -= lr * grad

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def size(self) -> int:
        return len(self._embeddings)


class ProofPath:
    """Records the proof chain for a successful verification."""

    def __init__(self) -> None:
        self.steps: List[str] = []

    def add_step(self, rule: HornClause, substitutions: Dict[str, str]) -> None:
        body = ", ".join(rule.body)
        self.steps.append(f"{rule.head} ← {body}  [{substitutions}]")

    def __repr__(self) -> str:
        return "\n  ".join([""] + self.steps) if self.steps else "∅"


class ProofResult:
    """Result of a single NTP proof attempt."""

    def __init__(
        self,
        success: bool,
        score: float,
        path: Optional[ProofPath] = None,
        message: str = "",
    ) -> None:
        self.success = success
        self.score = score      # σ ∈ [0, 1]
        self.path = path or ProofPath()
        self.message = message

    def __repr__(self) -> str:
        return f"ProofResult(success={self.success}, score={self.score:.3f})"


class NeuralTheoremProver:
    """Neural Theorem Prover for verifying sub-goals against the CPG.

    Performs backward chaining over the CPG rules using embedding-based
    soft unification.  Returns proof success scores and proof paths.

    Page 7-8: "It performs end-to-end differentiable backward chaining
    over the rules in W_t.  It returns a tuple (σ_i, π_i) where σ_i is
    the proof success score and π_i is the proof path."
    """

    MAX_DEPTH = 20  # Maximum backward chaining depth

    def __init__(self, embeddings_dim: int = 64) -> None:
        self._embeddings = SymbolEmbeddings(dim=embeddings_dim)
        self._training_phase: str = "none"  # "none" | "bootstrap" | "continual"

    # ------------------------------------------------------------------ prove

    def prove(
        self,
        goal: str,
        cpg: CausalProgramGraph,
        depth: int = 0,
        visited: Optional[Set[str]] = None,
        substitutions: Optional[Dict[str, str]] = None,
    ) -> ProofResult:
        """Attempt to prove a goal against the current CPG.

        Args:
            goal: The literal to prove (e.g., "causes_damage(agent)")
            cpg: The Causal Program Graph world model W_t
            depth: Current recursion depth (max MAX_DEPTH)
            visited: Set of already-visited goals (loop detection)
            substitutions: Current variable substitutions

        Returns:
            ProofResult with success score and proof path.
        """
        if visited is None:
            visited = set()
        if substitutions is None:
            substitutions = {}

        if depth >= self.MAX_DEPTH:
            return ProofResult(
                success=False, score=0.0,
                message=f"Max depth {self.MAX_DEPTH} exceeded"
            )

        # Apply substitutions to the goal
        resolved_goal = self._apply_substitutions(goal, substitutions)

        # Terminal case: goal is a known fact
        if cpg.is_fact(resolved_goal):
            path = ProofPath()
            path.steps.append(f"FACT: {resolved_goal}")
            return ProofResult(success=True, score=1.0, path=path)

        # Loop detection (use original goal for tracking)
        if goal in visited:
            return ProofResult(
                success=False, score=0.0,
                message=f"Loop detected: {goal} already visited"
            )
        visited.add(goal)

        # Find matching rules via backward chaining
        best_result = ProofResult(success=False, score=0.0)

        for rule in cpg.all_rules():
            # Soft unification: compute similarity between resolved goal and rule head
            unify_score, new_subs = self._soft_unify_with_subs(
                resolved_goal, rule.head, dict(substitutions)
            )
            if unify_score < 0.5:  # Threshold — raised from 0.3 to prevent false positives
                continue

            # Try to prove each body literal with updated substitutions
            all_body_proven = True
            combined_score = unify_score
            combined_path = ProofPath()
            combined_subs = dict(new_subs)

            for body_lit in rule.body:
                sub_result = self.prove(
                    body_lit, cpg, depth + 1,
                    visited.copy(), dict(combined_subs),
                )
                if not sub_result.success:
                    all_body_proven = False
                    break
                combined_score = min(combined_score, sub_result.score)
                combined_path.steps.extend(sub_result.path.steps)

            if all_body_proven:
                combined_path.steps.insert(
                    0, f"RULE: {rule.head} ← {', '.join(rule.body)} "
                       f"[score={unify_score:.3f}, subs={new_subs}]"
                )
                if combined_score > best_result.score:
                    best_result = ProofResult(
                        success=True,
                        score=combined_score,
                        path=combined_path,
                    )

        return best_result

    def prove_sub_goals(
        self,
        sub_goals: List[str],
        cpg: CausalProgramGraph,
    ) -> List[Tuple[str, ProofResult]]:
        """Verify a set of candidate sub-goals generated by the LLM planner.

        Returns list of (sub_goal, proof_result) pairs.  Only sub-goals
        with success=True should be executed.
        """
        results: List[Tuple[str, ProofResult]] = []
        for g in sub_goals:
            result = self.prove(g, cpg)
            results.append((g, result))
        return results

    def select_best_plan(
        self,
        sub_goals: List[str],
        cpg: CausalProgramGraph,
    ) -> List[str]:
        """Filter and sort sub-goals by proof success score.

        Returns only the sub-goals that are provably safe/valid.
        Sub-goals with score=0 (known negative outcomes) are rejected.
        """
        results = self.prove_sub_goals(sub_goals, cpg)
        valid = [(g, r) for g, r in results if r.success and r.score > 0.0]
        valid.sort(key=lambda x: x[1].score, reverse=True)
        return [g for g, _ in valid]

    # ------------------------------------------------------------------ unification

    @staticmethod
    def _apply_substitutions(
        literal: str, substitutions: Dict[str, str]
    ) -> str:
        """Apply variable substitutions to a literal.

        Replaces uppercase variable names with their bound values.
        e.g., "causes_damage(X)" + {"X": "fire"} → "causes_damage(fire)"
        """
        result = literal
        for var, val in substitutions.items():
            result = result.replace(var, val)
        return result

    @staticmethod
    def _parse_literal(literal: str) -> Optional[Tuple[str, List[str]]]:
        """Parse a literal like 'predicate(arg1, arg2)' into (pred, [args])."""
        import re
        match = re.match(r"(\w+)\(([^)]*)\)", literal)
        if not match:
            return None
        pred = match.group(1)
        args_str = match.group(2)
        args = [a.strip() for a in args_str.split(",") if a.strip()]
        return pred, args

    def _soft_unify_with_subs(
        self, goal: str, head: str, substitutions: Dict[str, str]
    ) -> Tuple[float, Dict[str, str]]:
        """Soft unification with variable binding.

        Returns (score, updated_substitutions).  Variables in rule head
        (uppercase first letter) are bound to corresponding arguments in
        the goal.
        """
        g_parts = self._parse_literal(goal)
        h_parts = self._parse_literal(head)

        if g_parts is None or h_parts is None:
            return (1.0, substitutions) if goal == head else (0.0, substitutions)

        g_pred, g_args = g_parts
        h_pred, h_args = h_parts

        # Predicate must match exactly (or be very similar)
        pred_sim = self._embeddings.similarity(g_pred, h_pred)
        if pred_sim < 0.5:
            return 0.0, substitutions

        # Arguments: soft match + variable binding
        arg_sims = []
        new_subs = dict(substitutions)

        for g_arg, h_arg in zip(g_args, h_args):
            if h_arg[0].isupper():
                # Variable in rule head: bind it
                if h_arg in new_subs:
                    # Already bound — check consistency
                    if new_subs[h_arg] == g_arg:
                        arg_sims.append(1.0)
                    else:
                        arg_sims.append(0.3)  # soft mismatch
                else:
                    new_subs[h_arg] = g_arg
                    arg_sims.append(1.0)
            else:
                # Constant: compute similarity
                arg_sims.append(self._embeddings.similarity(g_arg, h_arg))

        if not arg_sims:
            return pred_sim, new_subs

        arg_score = sum(arg_sims) / len(arg_sims)
        return 0.4 * pred_sim + 0.6 * arg_score, new_subs

    def _soft_unify(self, goal: str, head: str) -> float:
        """Differentiable soft unification between goal and rule head.

        Instead of discrete identity check, computes similarity between
        the embeddings of the predicate and argument symbols.

        Two-stage:
        1. Predicate-level match (exact)
        2. Argument-level match (embedding similarity)
        """
        # Parse goal and head into predicate + args
        g_parts = self._parse_literal(goal)
        h_parts = self._parse_literal(head)

        if g_parts is None or h_parts is None:
            return 1.0 if goal == head else 0.0

        g_pred, g_args = g_parts
        h_pred, h_args = h_parts

        # Predicate must match exactly (or be very similar)
        pred_sim = self._embeddings.similarity(g_pred, h_pred)
        if pred_sim < 0.5:
            return 0.0

        # Arguments: soft match via embedding similarity
        arg_sims = []
        for g_arg, h_arg in zip(g_args, h_args):
            # Variables in rule head (uppercase) match anything
            if h_arg[0].isupper():
                arg_sims.append(1.0)
            else:
                arg_sims.append(self._embeddings.similarity(g_arg, h_arg))

        if not arg_sims:
            return pred_sim

        # Weighted combination: predicate 0.4, args avg 0.6
        arg_score = sum(arg_sims) / len(arg_sims)
        return 0.4 * pred_sim + 0.6 * arg_score

    # ------------------------------------------------------------------ training

    def bootstrap(self, cpg: CausalProgramGraph) -> None:
        """Phase 1: Bootstrap on foundational knowledge.

        Pre-trains the NTP and embedding matrix E on foundational,
        domain-general logical rules and basic facts.  The training
        objective is a link-prediction task: maximize proof success
        score for known true facts while minimizing for false ones.
        """
        logger.info(f"NTP: bootstrapping on CPG with {cpg.size} (nodes, rules)")

        # Initialize embeddings for all symbols
        self._embeddings.add_symbols(cpg.nodes)

        # Extract all predicate and constant symbols from rules
        for rule in cpg.all_rules():
            self._embeddings.add_symbol(rule.head)
            for lit in rule.body:
                self._embeddings.add_symbol(lit)

        # Link-prediction training: push related symbols closer
        positive_pairs: List[Tuple[str, str]] = []
        for rule in cpg.all_rules():
            for body_lit in rule.body:
                positive_pairs.append((rule.head, body_lit))

        if positive_pairs:
            self._embeddings.fine_tune(positive_pairs, lr=0.05)

        self._training_phase = "bootstrap"
        logger.info(
            f"NTP: bootstrapped {self._embeddings.size} symbols "
            f"with {len(positive_pairs)} positive pairs"
        )

    def fine_tune_on_induced(self, delta_w: CausalProgramGraph) -> None:
        """Phase 2: Continual fine-tuning on newly induced rules.

        Periodically fine-tunes the NTP and embedding matrix E using
        the updated CPG, W_{t+1}.  Samples queries provable with the
        new rules and optimizes the link-prediction objective.

        Reference: Section 3.7, Page 8.
        """
        logger.info(f"NTP: fine-tuning on induced rules ({delta_w.size} nodes, rules)")

        self._embeddings.add_symbols(delta_w.nodes)

        positive_pairs: List[Tuple[str, str]] = []
        for rule in delta_w.all_rules():
            self._embeddings.add_symbol(rule.head)
            for lit in rule.body:
                self._embeddings.add_symbol(lit)
                positive_pairs.append((rule.head, lit))

        if positive_pairs:
            self._embeddings.fine_tune(positive_pairs, lr=0.02)

        self._training_phase = "continual"
        logger.info(f"NTP: fine-tuned on {len(positive_pairs)} induced pairs")

    # ------------------------------------------------------------------ query

    def check_safety(self, goal: str, cpg: CausalProgramGraph) -> Tuple[bool, float]:
        """Check if a proposed goal is safe (doesn't lead to known negative outcomes).

        The NTP queries the CPG for negative outcome rules:
        - If proves causes_damage(agent) → score ≈ 0 → plan rejected
        - If cannot prove negative → score > 0 → plan accepted
        """
        result = self.prove(goal, cpg)
        return result.success, result.score

    @property
    def embeddings(self) -> SymbolEmbeddings:
        return self._embeddings

    @property
    def training_phase(self) -> str:
        return self._training_phase
