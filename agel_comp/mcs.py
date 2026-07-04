"""
Minimal Contrastive Search (MCS) — causal attribution from experience.

Stage 1 of the Grounding Function G.  When a prediction error occurs
(e_fail), MCS searches episodic memory for a "minimal pair" success
experience with the same action but expected outcome.  Computes the
state difference ΔS = C_fail - C_success.  If ΔS is a singleton, that
literal is identified as the most probable causal antecedent.

Reference: Shahid & Rothe (2026), Section 3.6, Stage 1, Page 6-7.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Set, Tuple

from agel_comp.episodic_memory import Episode, EpisodicMemory

logger = logging.getLogger(__name__)


class MCSPredictionError:
    """Structured prediction error for MCS input."""

    def __init__(
        self,
        state: List[str],
        actions: List[str],
        expected_feedback: str,
        actual_feedback: str,
    ) -> None:
        self.state = state
        self.actions = actions
        self.expected_feedback = expected_feedback
        self.actual_feedback = actual_feedback

    def to_episode(self) -> Episode:
        return Episode(
            state=self.state,
            actions=self.actions,
            feedback=[self.actual_feedback],
        )


class MCSResult:
    """Result of an MCS search."""

    def __init__(
        self,
        success: bool,
        causal_literal: Optional[str] = None,
        delta_s: Optional[Set[str]] = None,
        failure_state: Optional[Set[str]] = None,
        success_state: Optional[Set[str]] = None,
        reason: str = "",
    ) -> None:
        self.success = success
        self.causal_literal = causal_literal
        self.delta_s = delta_s
        self.failure_state = failure_state
        self.success_state = success_state
        self.reason = reason

    def __repr__(self) -> str:
        if self.success:
            return f"MCSResult(success=True, causal={self.causal_literal})"
        return f"MCSResult(success=False, reason={self.reason})"


class MinimalContrastiveSearch:
    """Implements the MCS algorithm from AGEL-Comp.

    The algorithm:
    1. Triggered by a prediction error tuple e_fail = (S_t, A_t, F_actual)
    2. Searches episodic memory M for a "minimal pair" e_success that:
       (a) involved the same action A_t (or semantically equivalent)
       (b) resulted in the expected outcome F_expected
    3. Compares state literals C_fail (from S_t) and C_success
    4. Computes ΔS = C_fail - C_success
    5. If ΔS is exactly one literal (a "singleton"), identifies it as
       the most probable causal antecedent for the failure
    6. Formulates h_causal (e.g., causes_damage(fire))
    """

    def __init__(self, memory: EpisodicMemory) -> None:
        self._memory = memory

    def search(
        self,
        error: MCSPredictionError,
    ) -> MCSResult:
        """Run MCS on a prediction error.

        Args:
            error: Struct describing the failure (state, action,
                   expected feedback, actual feedback).

        Returns:
            MCSResult with the causal literal if found.
        """
        fail_state_set = frozenset(error.state)
        fail_action = error.actions

        # Step 2: Search memory for minimal pair
        # (a) Same action
        # (b) Resulted in expected outcome
        candidates: List[Episode] = []
        for ep in self._memory._buffer:
            # Check action equivalence (exact match or semantic)
            if not self._actions_match(fail_action, ep.actions):
                continue
            # Check expected outcome in feedback
            if not self._feedback_contains(ep.feedback, error.expected_feedback):
                continue
            candidates.append(ep)

        if not candidates:
            return MCSResult(
                success=False,
                reason=f"No success experience found with action={fail_action} "
                       f"and expected feedback='{error.expected_feedback}'",
            )

        # Step 3-5: Compare state differences for each candidate.
        # Pick the one with minimal |ΔS|.
        best_delta: Optional[Set[str]] = None
        best_fail: Optional[Set[str]] = None
        best_succ: Optional[Set[str]] = None
        best_delta_size = float("inf")

        for ep in candidates:
            success_set = ep.state_set()
            delta = fail_state_set - success_set  # C_fail - C_success

            if len(delta) < best_delta_size:
                best_delta_size = len(delta)
                best_delta = set(delta)
                best_fail = set(fail_state_set)
                best_succ = set(success_set)

        if best_delta is None:
            return MCSResult(success=False, reason="No valid state comparison")

        delta, fail_s, succ_s = best_delta, best_fail, best_succ  # type: ignore[assignment]

        # Step 5: Singleton check
        if len(delta) != 1:
            return MCSResult(
                success=False,
                delta_s=delta,
                failure_state=fail_s,
                success_state=succ_s,
                reason=f"ΔS size is {len(delta)}, not a singleton. "
                       f"Cannot isolate causal antecedent: {sorted(delta)}",
            )

        causal_literal = next(iter(delta))

        # Step 5-6: Formulate causal hypothesis
        # The paper: "formulates a specific, grounded causal hypothesis, h_causal"
        # e.g., is(fire, loc1) → causes_damage(fire)
        causal_hypothesis = self._formulate_causal_hypothesis(
            causal_literal, error.actual_feedback
        )

        return MCSResult(
            success=True,
            causal_literal=causal_hypothesis,
            delta_s=delta,
            failure_state=fail_s,
            success_state=succ_s,
        )

    @staticmethod
    def _actions_match(actions_a: List[str], actions_b: List[str]) -> bool:
        """Check if two action lists are semantically equivalent.

        In the strict implementation this would use semantic similarity.
        For now: exact match or one list is subset of the other.
        """
        # Exact match
        if actions_a == actions_b:
            return True
        # Subset: fail actions are a subset of success actions
        set_a = set(actions_a)
        set_b = set(actions_b)
        if set_a.issubset(set_b) or set_b.issubset(set_a):
            return True
        # Overlap threshold: at least half the actions match
        common = set_a & set_b
        if len(common) >= max(1, min(len(set_a), len(set_b)) // 2):
            return True
        return False

    @staticmethod
    def _feedback_contains(feedback: List[str], expected: str) -> bool:
        """Check if expected feedback appears in episode feedback."""
        for f in feedback:
            if expected.lower() in f.lower():
                return True
        return False

    @staticmethod
    def _formulate_causal_hypothesis(
        causal_literal: str,
        actual_feedback: str,
    ) -> str:
        """Formulate the grounded causal hypothesis h_causal.

        Example:
          causal_literal = "at(fire,3,1)" or "is_harmful(fire)"
          actual_feedback = "HP: -10"
          → "causes_damage(fire)"

        Extracts the entity from the literal and connects it to
        the type of negative feedback received.
        """
        import re

        # Extract the entity (first argument) from a predicate literal
        # "at(fire,3,1)" → ("at", "fire")
        # "is_harmful(fire)" → ("is_harmful", "fire")
        # "fire" → ("fire",)
        match = re.match(r"(\w+)\((\w+)", causal_literal)
        if match:
            entity = match.group(2)
        else:
            entity = causal_literal

        # Determine effect type from feedback
        if "HP" in actual_feedback or "damage" in actual_feedback.lower():
            return f"causes_damage({entity})"
        if "blocked" in actual_feedback.lower():
            return f"blocks_path({entity})"
        if "heal" in actual_feedback.lower() or "HP: +" in actual_feedback:
            return f"heals({entity})"

        return f"causes_effect({entity})"
