"""
AGEL Agent — the main Perception-Action-Learning Loop.

Implements Algorithm 1 from Shahid & Rothe (2026), Page 9.

The agent alternates between:
  - Acting: Perceive environment → LLM plans → NTP verifies → Execute
  - Learning: On prediction error → MCS causal attribution → ILP induction → CPG update

Reference: Shahid & Rothe (2026), Section 4, Algorithm 1.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from agel_comp.cpg import CausalProgramGraph, HornClause
from agel_comp.episodic_memory import EpisodicMemory, Episode
from agel_comp.ilp import ILPEngine
from agel_comp.mcs import MCSPredictionError, MCSResult, MinimalContrastiveSearch
from agel_comp.ntp import NeuralTheoremProver, ProofResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Agent configuration
# ---------------------------------------------------------------------------


class AGELConfig:
    """Configuration for the AGEL agent."""

    def __init__(
        self,
        episodic_memory_capacity: int = 1000,
        ntp_embedding_dim: int = 64,
        learn_every_n_episodes: int = 1,
        enable_ntp: bool = True,
        enable_ilp: bool = True,
        max_iterations: int = 100,
        verbose: bool = False,
    ) -> None:
        self.episodic_memory_capacity = episodic_memory_capacity
        self.ntp_embedding_dim = ntp_embedding_dim
        self.learn_every_n_episodes = learn_every_n_episodes
        self.enable_ntp = enable_ntp
        self.enable_ilp = enable_ilp
        self.max_iterations = max_iterations
        self.verbose = verbose


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


class AGELMetrics:
    """Tracks agent performance metrics (Section 5.4, Table 2)."""

    def __init__(self) -> None:
        self.total_quests: int = 0
        self.successful_quests: int = 0
        self.first_try_successes: int = 0
        self.total_iterations: int = 0
        self.total_interactions: int = 0
        self.adaptation_trials: int = 0
        self.rules_learned: int = 0
        self.start_time: float = time.time()

    @property
    def quest_success_rate(self) -> float:
        if self.total_quests == 0:
            return 0.0
        return (self.successful_quests / self.total_quests) * 100

    @property
    def first_try_rate(self) -> float:
        if self.total_quests == 0:
            return 0.0
        return (self.first_try_successes / self.total_quests) * 100

    @property
    def avg_iterations(self) -> float:
        if self.total_quests == 0:
            return 0.0
        return self.total_iterations / self.total_quests

    @property
    def avg_time(self) -> float:
        return time.time() - self.start_time

    @property
    def sample_efficiency(self) -> float:
        if self.total_quests == 0:
            return 0.0
        return self.total_interactions / self.total_quests

    def to_dict(self) -> Dict:
        return {
            "quest_success_rate": self.quest_success_rate,
            "first_try_success_rate": self.first_try_rate,
            "avg_iterations": self.avg_iterations,
            "avg_time_s": self.avg_time,
            "avg_sample_efficiency": self.sample_efficiency,
            "adaptation_trials": self.adaptation_trials,
            "rules_learned": self.rules_learned,
            "total_quests": self.total_quests,
            "successful_quests": self.successful_quests,
        }


# ---------------------------------------------------------------------------
# The AGEL Agent
# ---------------------------------------------------------------------------


class AGELAgent:
    """AGEL-Comp neuro-symbolic agent.

    Wires together:
      - World Model (CPG) W_t
      - Episodic Memory M
      - MCS for causal attribution
      - ILP engine for rule induction
      - NTP for plan verification
    """

    def __init__(
        self,
        config: Optional[AGELConfig] = None,
        planner: Optional[Callable[..., List[str]]] = None,
    ) -> None:
        self.config = config or AGELConfig()
        self.metrics = AGELMetrics()

        # Core components
        self.world_model: CausalProgramGraph = CausalProgramGraph()
        self.episodic_memory: EpisodicMemory = EpisodicMemory(
            capacity=self.config.episodic_memory_capacity
        )
        self.ntp: NeuralTheoremProver = NeuralTheoremProver(
            embeddings_dim=self.config.ntp_embedding_dim
        )
        self.ilp: ILPEngine = ILPEngine()
        self.mcs: MinimalContrastiveSearch = MinimalContrastiveSearch(
            self.episodic_memory
        )

        # External planner (LLM callable)
        self._planner: Optional[Callable[..., List[str]]] = planner

        # Episode counter for periodic learning
        self._episode_count: int = 0

    # ------------------------------------------------------------------
    # Algorithm 1: Perceive And Act
    # ------------------------------------------------------------------

    def perceive_and_act(
        self,
        goal: str,
        state: Dict[str, Any],
        available_actions: List[str],
    ) -> List[Episode]:
        """Execute one perception-action cycle.

        Args:
            goal: The agent's current goal G
            state: Environment state S_t as dict
            available_actions: Actions the environment currently allows

        Returns:
            List of episodes (one per executed action)
        """
        # Step 2: Perceive
        percept = self._perceive(state)
        if self.config.verbose:
            logger.info(f"  Percept: {percept}")

        # Step 3: Plan — generate candidate sub-goals
        sub_goals = self._plan(goal, percept, available_actions)

        # Step 3 (NTP): Verify sub-goals
        verified_actions: List[str] = []
        if self.config.enable_ntp:
            verified_actions = self.ntp.select_best_plan(sub_goals, self.world_model)
            if self.config.verbose:
                logger.info(f"  Sub-goals proposed: {sub_goals}")
                logger.info(f"  NTP verified: {verified_actions}")
        else:
            # w/o NTP: take LLM proposals as-is
            verified_actions = sub_goals[:1]  # take first if no NTP

        if not verified_actions:
            # No verified plan — try the first proposal anyway
            verified_actions = sub_goals[:1] if sub_goals else available_actions[:1]

        # Step 4-5: Execute actions and collect feedback
        episodes: List[Episode] = []
        expected_feedback = ""

        for action in verified_actions:
            # Execute in environment (caller provides this later)
            # For now, record the intent
            state_literals = self._state_to_literals(state)

            # Predict expected feedback using NTP
            if self.config.enable_ntp:
                expected_feedback = self._predict_feedback(action)

            episode = Episode(
                state=state_literals,
                actions=[action],
                feedback=[],  # filled after execution
            )
            episodes.append(episode)

        return episodes

    def process_feedback(
        self,
        episodes: List[Episode],
        feedback: List[str],
    ) -> None:
        """Record feedback for executed episodes.

        Args:
            episodes: Episodes from perceive_and_act
            feedback: Actual feedback signals F_t from environment
        """
        for i, ep in enumerate(episodes):
            if i < len(feedback):
                ep.feedback = [feedback[i]]
                ep.timestamp = time.time()
            self.episodic_memory.record(ep)
            self._episode_count += 1

    # ------------------------------------------------------------------
    # Algorithm 1: Learn From Experience
    # ------------------------------------------------------------------

    def learn_from_experience(self) -> Optional[CausalProgramGraph]:
        """Run the learning cycle: MCS → ILP → CPG update.

        Checks recent episodes for prediction errors and induces new rules.

        Returns:
            ΔW (newly induced rules), or None if no learning occurred.
        """
        if not self.config.enable_ilp:
            return None

        recent = self.episodic_memory.get_recent(n=10)
        if not recent:
            return None

        # Check for negative feedback (prediction errors)
        for ep in recent:
            for fb in ep.feedback:
                if self._is_negative_feedback(fb):
                    # Found a failure — run MCS
                    return self._learn_from_failure(ep)

        return None

    def _learn_from_failure(self, failure_ep: Episode) -> Optional[CausalProgramGraph]:
        """Run MCS + ILP on a failure episode."""
        if self.config.verbose:
            logger.info(f"  Learning from failure: {failure_ep.feedback}")

        # Expected: neutral outcome (no damage)
        expected = "HP: 0"

        error = MCSPredictionError(
            state=failure_ep.state,
            actions=failure_ep.actions,
            expected_feedback=expected,
            actual_feedback=failure_ep.feedback[0] if failure_ep.feedback else "",
        )

        mcs_result = self.mcs.search(error)

        if not mcs_result.success:
            if self.config.verbose:
                logger.info(f"  MCS failed: {mcs_result.reason}")
            return None

        if self.config.verbose:
            logger.info(f"  MCS found causal: {mcs_result.causal_literal}")

        self.metrics.adaptation_trials += 1

        # Stage 2: ILP induction
        if mcs_result.causal_literal:
            delta_w = self.ilp.induce_from_failure(
                mcs_result.causal_literal, self.world_model
            )
            if delta_w is not None:
                # W_{t+1} ← W_t ∪ ΔW
                self.world_model.union(delta_w)
                self.metrics.rules_learned += len(delta_w.all_rules())

                # NTP Phase 2: fine-tune on induced rules
                if self.config.enable_ntp:
                    self.ntp.fine_tune_on_induced(delta_w)

                if self.config.verbose:
                    logger.info(
                        f"  Learned {len(delta_w.all_rules())} rules: "
                        f"{delta_w.all_rules()}"
                    )

                return delta_w

        return None

    # ------------------------------------------------------------------
    # Main agent loop (Algorithm 1, lines 13-19)
    # ------------------------------------------------------------------

    def run_quest(
        self,
        quest_id: str,
        goal: str,
        states_and_actions: List[Tuple[Dict[str, Any], List[str]]],
        feedback_fn: Callable[[str, Dict[str, Any]], str],
        expected_outcome: Optional[str] = None,
    ) -> bool:
        """Run a single quest.

        Args:
            quest_id: Quest identifier
            goal: Agent's goal G
            states_and_actions: List of (state, available_actions) for each step
            feedback_fn: Function(action, state) → feedback string
            expected_outcome: If set, quest succeeds when this appears in feedback

        Returns:
            True if quest succeeded
        """
        self.metrics.total_quests += 1
        quest_iterations = 0
        success = False
        first_try = True

        for step_idx, (state, available_actions) in enumerate(states_and_actions):
            quest_iterations += 1
            self.metrics.total_iterations += 1
            self.metrics.total_interactions += 1

            # ── ACT ──────────────────────────────────────────
            episodes = self.perceive_and_act(goal, state, available_actions)

            if not episodes:
                continue

            # Execute and get feedback
            feedback: List[str] = []
            for ep in episodes:
                for action in ep.actions:
                    fb = feedback_fn(action, state)
                    feedback.append(fb)
                    if expected_outcome and expected_outcome in fb:
                        success = True
                        if first_try and step_idx == 0:
                            self.metrics.first_try_successes += 1

            # Record feedback
            self.process_feedback(episodes, feedback)

            # ── LEARN ────────────────────────────────────────
            if self._episode_count % self.config.learn_every_n_episodes == 0:
                self.learn_from_experience()

            first_try = False

            if success:
                break

        if success:
            self.metrics.successful_quests += 1

        if self.config.verbose:
            logger.info(
                f"  Quest '{quest_id}': {'SUCCESS' if success else 'FAIL'} "
                f"({quest_iterations} iterations)"
            )

        return success

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _perceive(self, state: Dict[str, Any]) -> List[str]:
        """Translate raw state S_t into structured percept P_t.

        P_t is a set of ground literals representing the agent's
        current knowledge of the environment's entities and states.
        """
        literals: List[str] = []

        # Map state dict entries to literals
        for key, value in state.items():
            if isinstance(value, bool):
                if value:
                    literals.append(f"{key}")
            elif isinstance(value, str):
                literals.append(f"{key}({value})")
            elif isinstance(value, (int, float)):
                if key.startswith("is_"):
                    literals.append(f"{key}")
                else:
                    literals.append(f"{key}({value})")
            elif isinstance(value, list):
                for v in value:
                    literals.append(f"{key}({v})")
            elif isinstance(value, dict):
                for k, v in value.items():
                    literals.append(f"{key}_{k}({v})")

        return literals

    def _plan(
        self,
        goal: str,
        percept: List[str],
        available_actions: List[str],
    ) -> List[str]:
        """Generate candidate sub-goals / action plans.

        If an external planner (LLM) is provided, uses it.
        Otherwise falls back to heuristic planning using the CPG.
        """
        if self._planner is not None:
            return self._planner(goal, percept, available_actions)

        # Heuristic: return all available actions as candidates
        # The NTP will filter unsafe ones
        return list(available_actions)

    def _predict_feedback(self, action: str) -> str:
        """Predict expected feedback for an action using NTP + CPG."""
        # Check if action leads to negative outcomes
        neg_goals = [
            f"causes_damage({action})",
            f"blocks_path({action})",
            f"causes_death({action})",
        ]
        for g in neg_goals:
            success, score = self.ntp.check_safety(g, self.world_model)
            if success and score > 0.5:
                return "HP: -10"  # damage predicted

        return "HP: 0"  # neutral expected

    @staticmethod
    def _state_to_literals(state: Dict[str, Any]) -> List[str]:
        """Convert state dict to list of ground literal strings."""
        literals: List[str] = []
        for key, value in state.items():
            if isinstance(value, bool) and value:
                literals.append(key)
            elif isinstance(value, str):
                literals.append(f"{key}({value})")
            elif isinstance(value, (int, float)):
                literals.append(f"{key}({value})")
            elif isinstance(value, list):
                for v in value:
                    literals.append(f"{key}({v})")
        return sorted(literals)

    @staticmethod
    def _is_negative_feedback(fb: str) -> bool:
        """Check if feedback indicates a negative outcome (prediction error)."""
        negative_markers = [
            "HP: -", "damage", "lost", "failed", "blocked",
            "died", "death", "Game Over",
        ]
        fb_lower = fb.lower()
        return any(m.lower() in fb_lower for m in negative_markers)

    # ------------------------------------------------------------------
    # Bootstrap and serialization
    # ------------------------------------------------------------------

    def bootstrap(self, foundational_rules: List[HornClause]) -> None:
        """Phase 1: Bootstrap the NTP on foundational knowledge."""
        for rule in foundational_rules:
            self.world_model.add_rule(rule)
        self.ntp.bootstrap(self.world_model)
        logger.info(
            f"AGEL: bootstrapped with {len(foundational_rules)} rules, "
            f"CPG size={self.world_model.size}"
        )

    def add_foundational_knowledge(
        self, facts: List[str], rules: List[HornClause]
    ) -> None:
        """Add foundational facts and rules to the CPG."""
        self.world_model.add_facts(facts)
        self.world_model.add_rules(rules)

    def to_json(self) -> str:
        """Serialize the agent's state to JSON."""
        return json.dumps(
            {
                "world_model": self.world_model.to_dict(),
                "episodic_memory": self.episodic_memory.to_list(),
                "metrics": self.metrics.to_dict(),
                "config": {
                    "enable_ntp": self.config.enable_ntp,
                    "enable_ilp": self.config.enable_ilp,
                },
            },
            indent=2,
        )

    def summary(self) -> str:
        """Return a human-readable summary of the agent's state."""
        m = self.metrics
        return (
            f"AGEL Comp Agent\n"
            f"  CPG: {self.world_model.size[0]} nodes, {self.world_model.size[1]} rules\n"
            f"  Memory: {self.episodic_memory.size} episodes "
            f"({self.episodic_memory.total_recorded} total)\n"
            f"  NTP: embeddings={self.ntp.embeddings.size}, "
            f"phase={self.ntp.training_phase}\n"
            f"  ILP: {self.ilp.induced_count} rules induced\n"
            f"  Metrics:\n"
            f"    Quests: {m.successful_quests}/{m.total_quests} "
            f"({m.quest_success_rate:.1f}%)\n"
            f"    First-try: {m.first_try_rate:.1f}%\n"
            f"    Avg iterations: {m.avg_iterations:.1f}\n"
            f"    Rules learned: {m.rules_learned}\n"
            f"    Adaptation trials: {m.adaptation_trials}"
        )
