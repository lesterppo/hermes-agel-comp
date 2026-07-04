"""
Hermes tool for AGEL-Comp neuro-symbolic reasoning.

Exposes the AGEL-Comp framework to Hermes agents, enabling:
  - CPG (Causal Program Graph) world model queries
  - Deductive-abductive learning cycle
  - NTP-based plan verification
  - Retro Quest simulation testing

Reference: Shahid & Rothe (2026), arXiv:2604.26522v1
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

# Lazy imports to avoid circular dependencies
_AGEL_AGENT = None
_WORLD_MODEL = None


def _get_agel_home() -> Path:
    return get_hermes_home() / "agel_comp"


def _load_or_create_world_model() -> Any:
    """Load the persistent CPG world model, or create a new one."""
    global _WORLD_MODEL
    if _WORLD_MODEL is not None:
        return _WORLD_MODEL

    from agel_comp.cpg import CausalProgramGraph

    cpg_path = _get_agel_home() / "world_model.json"
    if cpg_path.exists():
        try:
            _WORLD_MODEL = CausalProgramGraph.from_json(cpg_path.read_text())
            return _WORLD_MODEL
        except Exception:
            pass

    _WORLD_MODEL = CausalProgramGraph()
    return _WORLD_MODEL


def _save_world_model() -> None:
    """Persist the CPG to disk."""
    global _WORLD_MODEL
    if _WORLD_MODEL is None:
        return
    cpg_path = _get_agel_home() / "world_model.json"
    cpg_path.parent.mkdir(parents=True, exist_ok=True)
    cpg_path.write_text(_WORLD_MODEL.to_json())


# ---------------------------------------------------------------------------
# Tool handler
# ---------------------------------------------------------------------------

AGEL_COMP_SCHEMA = {
    "name": "agel_comp",
    "description": (
        "Neuro-symbolic reasoning with AGEL-Comp framework. "
        "Use this to query/update the Causal Program Graph (CPG) world model, "
        "verify plans with the Neural Theorem Prover (NTP), run the "
        "deductive-abductive learning cycle, or test in the Retro Quest "
        "simulation. "
        "Actions: add_rule, query, prove, learn_from, list_rules, "
        "add_fact, run_quest, bootstrap, clear, status."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "add_rule", "query", "prove", "learn_from",
                    "list_rules", "add_fact", "run_quest",
                    "bootstrap", "clear", "status",
                ],
                "description": "Action to perform on the AGEL-Comp framework.",
            },
            "head": {
                "type": "string",
                "description": (
                    "For add_rule: the head literal (e.g., 'causes_damage(X)'). "
                    "For prove: the goal literal to prove."
                ),
            },
            "body": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "For add_rule: body literals (e.g., ['is_harmful(X)'])."
                ),
            },
            "source": {
                "type": "string",
                "enum": ["foundational", "induced", "user"],
                "default": "user",
                "description": "Source of the rule (default: user).",
            },
            "facts": {
                "type": "array",
                "items": {"type": "string"},
                "description": "For add_fact: list of ground literals to assert.",
            },
            "description_text": {
                "type": "string",
                "description": (
                    "For learn_from: description of the failure to learn from "
                    "(e.g., 'agent took damage from fire')."
                ),
            },
            "feedback": {
                "type": "string",
                "description": "For learn_from: actual feedback received.",
            },
            "state": {
                "type": "array",
                "items": {"type": "string"},
                "description": "For learn_from: state literals at failure time.",
            },
            "action_taken": {
                "type": "string",
                "description": "For learn_from: the action that was taken.",
            },
            "quest_id": {
                "type": "string",
                "description": "For run_quest: quest ID (q1-q5) or 'all'.",
            },
        },
    },
}


def agel_comp_tool(
    action: str = "status",
    head: Optional[str] = None,
    body: Optional[list[str]] = None,
    source: str = "user",
    facts: Optional[list[str]] = None,
    description_text: Optional[str] = None,
    feedback: Optional[str] = None,
    state: Optional[list[str]] = None,
    action_taken: Optional[str] = None,
    quest_id: Optional[str] = None,
    task_id: Optional[str] = None,
) -> str:
    """AGEL-Comp neuro-symbolic reasoning tool."""
    global _AGEL_AGENT

    cpg = _load_or_create_world_model()

    try:
        if action == "status":
            return _handle_status(cpg)

        elif action == "add_rule":
            return _handle_add_rule(cpg, head, body or [], source)

        elif action == "add_fact":
            return _handle_add_fact(cpg, facts or [])

        elif action == "list_rules":
            return _handle_list_rules(cpg)

        elif action == "query":
            return _handle_query(cpg, head or "")

        elif action == "prove":
            return _handle_prove(cpg, head or "")

        elif action == "learn_from":
            return _handle_learn_from(
                cpg, description_text, feedback, state, action_taken
            )

        elif action == "run_quest":
            return _handle_run_quest(quest_id or "all")

        elif action == "bootstrap":
            return _handle_bootstrap(cpg)

        elif action == "clear":
            return _handle_clear()

        else:
            return json.dumps({"error": f"Unknown action: {action}"})

    except Exception as e:
        logger.exception(f"agel_comp tool error: {e}")
        return json.dumps({"error": str(e)})


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------


def _handle_status(cpg: Any) -> str:
    nodes, rules = cpg.size
    return json.dumps({
        "ok": True,
        "nodes": nodes,
        "rules": rules,
        "rule_count_by_source": cpg._source_counts if hasattr(cpg, "_source_counts") else {},
        "facts": len(cpg.facts),
    })


def _handle_add_rule(cpg: Any, head: Optional[str], body: list[str], source: str) -> str:
    if not head:
        return json.dumps({"error": "head is required for add_rule"})
    if not body:
        return json.dumps({"error": "body is required for add_rule"})

    from agel_comp.cpg import HornClause
    rule = HornClause(head=head, body=body, source=source)
    cpg.add_rule(rule)
    _save_world_model()

    return json.dumps({
        "ok": True,
        "added": str(rule),
        "total_rules": cpg.size[1],
    })


def _handle_add_fact(cpg: Any, facts: list[str]) -> str:
    if not facts:
        return json.dumps({"error": "facts is required for add_fact"})

    cpg.add_facts(facts)
    _save_world_model()

    return json.dumps({
        "ok": True,
        "added_facts": len(facts),
        "total_facts": len(cpg.facts),
    })


def _handle_list_rules(cpg: Any) -> str:
    rules = cpg.all_rules()
    return json.dumps({
        "ok": True,
        "count": len(rules),
        "rules": [str(r) for r in rules],
    })


def _handle_query(cpg: Any, head: str) -> str:
    """Query CPG for rules matching a head."""
    if not head:
        return json.dumps({"error": "head is required for query"})

    rules = cpg.get_rules_for_head(head)
    return json.dumps({
        "ok": True,
        "head": head,
        "match_count": len(rules),
        "rules": [str(r) for r in rules],
    })


def _handle_prove(cpg: Any, goal: str) -> str:
    """Run NTP verification on a goal."""
    if not goal:
        return json.dumps({"error": "goal is required for prove"})

    from agel_comp.ntp import NeuralTheoremProver
    ntp = NeuralTheoremProver()
    ntp.bootstrap(cpg)

    result = ntp.prove(goal, cpg)
    return json.dumps({
        "ok": True,
        "goal": goal,
        "provable": result.success,
        "score": round(result.score, 4),
        "proof_path": str(result.path) if result.success else None,
        "message": result.message if not result.success else "",
    })


def _handle_learn_from(
    cpg: Any,
    description_text: Optional[str],
    feedback: Optional[str],
    state: Optional[list[str]],
    action_taken: Optional[str],
) -> str:
    """Run the MCS + ILP learning cycle with LLM fallback.

    When MCS fails to find a minimal pair (no prior success experience),
    falls back to heuristic causal attribution from the failure context.
    """
    from agel_comp.episodic_memory import EpisodicMemory, Episode
    from agel_comp.ilp import ILPEngine
    from agel_comp.mcs import MCSPredictionError, MinimalContrastiveSearch

    if not state or not action_taken or not feedback:
        return json.dumps({"error": "state, action_taken, and feedback are required"})

    memory = EpisodicMemory(capacity=100)
    fail_ep = Episode(state=state, actions=[action_taken], feedback=[feedback])
    memory.record(fail_ep)

    # Build a stripped success baseline (same action, no suspicious entities)
    suspicious_kw = ["secret", "fire", "harmful", "danger", "leak", "key", "token"]
    success_state = [s for s in state
                     if not any(kw in s.lower() for kw in suspicious_kw)]
    if not success_state:
        success_state = ["baseline()"]
    success_ep = Episode(state=success_state, actions=[action_taken], feedback=["HP: 0"])
    memory.record(success_ep)

    # MCS
    mcs = MinimalContrastiveSearch(memory)
    error = MCSPredictionError(
        state=state,
        actions=[action_taken],
        expected_feedback="HP: 0",
        actual_feedback=feedback,
    )
    mcs_result = mcs.search(error)

    causal_literal = None

    if mcs_result.success and mcs_result.causal_literal:
        causal_literal = mcs_result.causal_literal
    else:
        # LLM FALLBACK: heuristic causal attribution from failure context
        causal_literal = _heuristic_causal_attribution(
            state, action_taken, feedback, description_text
        )

    if not causal_literal:
        return json.dumps({
            "ok": True,
            "learned": False,
            "mcs_reason": mcs_result.reason,
            "fallback_reason": "No causal literal could be attributed",
        })

    # ILP
    ilp = ILPEngine()
    delta_w = ilp.induce_from_failure(causal_literal, cpg)

    if delta_w is not None:
        added = sum(1 for r in delta_w.all_rules() if cpg.add_rule(r))
        _save_world_model()
        return json.dumps({
            "ok": True,
            "learned": added > 0,
            "causal_literal": causal_literal,
            "mcs_used": mcs_result.success,
            "induced_rules": [str(r) for r in delta_w.all_rules()],
            "rules_added": added,
            "total_rules": cpg.size[1],
        })

    return json.dumps({
        "ok": True,
        "learned": False,
        "causal_literal": causal_literal,
        "reason": "ILP induction failed",
    })


def _heuristic_causal_attribution(
    state: list[str],
    action_taken: str,
    feedback: str,
    description_text: Optional[str],
) -> Optional[str]:
    """LLM-fallback causal attribution when MCS has no prior success.

    Analyzes the failure context to hypothesize what caused the negative outcome.
    In production, this would call the LLM; here we use domain heuristics.
    """
    # Check description for explicit hints
    combined = f"{' '.join(state)} {action_taken} {feedback}"
    if description_text:
        combined += f" {description_text}"
    combined_lower = combined.lower()

    # File safety heuristics
    if any(w in combined_lower for w in ["secret", "api_key", "token", "credential", "leak"]):
        for lit in state:
            if any(kw in lit.lower() for kw in ["secret", "key", "token", "credential", "env"]):
                # Extract entity from literal like "reading(env_file)"
                import re
                m = re.match(r"\w+\((\w+)\)", lit)
                if m:
                    entity = m.group(1)
                    return f"contains_secrets({entity})"

    # Command safety heuristics
    if any(w in combined_lower for w in ["rm ", "delete", "drop", "destroy", "sudo"]):
        for lit in state:
            if any(kw in lit.lower() for kw in ["command", "running", "exec"]):
                import re
                m = re.match(r"\w+\((\w+)\)", lit)
                if m:
                    return f"is_destructive({m.group(1)})"

    # Generic: try to extract an entity from the state literals
    import re
    for lit in state:
        m = re.match(r"\w+\((\w+)\)", lit)
        if m and m.group(1) not in ("agent", "terminal", "0", "1", "2", "3"):
            return f"causes_issue({m.group(1)})"

    return None


def _handle_run_quest(quest_id: str) -> str:
    """Run Retro Quest simulation."""
    from agel_comp.agent import AGELAgent, AGELConfig
    from agel_comp.cpg import CausalProgramGraph, HornClause
    from agel_comp.retro_quest import RetroQuestEnv, build_quest_curriculum

    # Load CPG
    cpg = _load_or_create_world_model()

    # Create agent
    config = AGELConfig(verbose=False)
    agent = AGELAgent(config=config)

    # Bootstrap with foundational knowledge if CPG is empty
    if cpg.size[1] == 0:
        foundational_rules = [
            HornClause("causes_damage(X)", ["is_harmful(X)"], "foundational"),
        ]
        agent.world_model = cpg  # Use the loaded CPG
        agent.world_model.add_rules(foundational_rules)
    else:
        agent.world_model = cpg

    # NTP bootstrap
    agent.ntp.bootstrap(agent.world_model)

    # Run quests
    if quest_id == "all":
        quests = build_quest_curriculum()
    else:
        all_quests = build_quest_curriculum()
        quests = [q for q in all_quests if q.quest_id == quest_id]
        if not quests:
            return json.dumps({"error": f"Quest not found: {quest_id}"})

    results = RetroQuestEnv.run_all_quests(agent, quests, verbose=False)

    _save_world_model()

    return json.dumps({
        "ok": True,
        "results": results,
        "metrics": agent.metrics.to_dict(),
        "summary": agent.summary(),
    })


def _handle_bootstrap(cpg: Any) -> str:
    """Bootstrap the CPG with coding-domain foundational knowledge."""
    from agel_comp.cpg import HornClause

    # Coding-domain foundational rules
    foundational = [
        # File safety
        HornClause("requires_approval(X)", ["contains_secrets(X)"], "foundational"),
        HornClause("dangerous_read(X)", ["is_config(X)", "contains_secrets(X)"], "foundational"),
        HornClause("safe_to_read(X)", ["is_public(X)"], "foundational"),
        # Command safety
        HornClause("dangerous_command(X)", ["is_destructive(X)"], "foundational"),
        HornClause("requires_sandbox(X)", ["modifies_system(X)"], "foundational"),
        # API safety
        HornClause("rate_limited(X)", ["is_free_tier(X)"], "foundational"),
    ]

    # Coding-domain foundational facts
    facts = [
        # Files that contain secrets
        "contains_secrets(env_file)",
        "contains_secrets(api_key_file)",
        "contains_secrets(ssh_key_file)",
        "contains_secrets(config_yaml)",
        # Files that are safe
        "is_public(README_md)",
        "is_public(pyproject_toml)",
        "is_public(source_code)",
        # Config files
        "is_config(config_yaml)",
        "is_config(env_file)",
        # Destructive commands
        "is_destructive(rm_rf)",
        "is_destructive(git_reset_hard)",
        "is_destructive(drop_database)",
        # System-modifying commands
        "modifies_system(sudo_command)",
        "modifies_system(pip_install)",
        "modifies_system(systemctl)",
        # Free-tier APIs
        "is_free_tier(openai_api)",
    ]

    added_rules = sum(1 for r in foundational if cpg.add_rule(r))
    added_facts = 0
    for f in facts:
        if not cpg.is_fact(f):
            cpg.add_fact(f)
            added_facts += 1
    _save_world_model()

    return json.dumps({
        "ok": True,
        "rules_added": added_rules,
        "facts_added": added_facts,
        "total_rules": cpg.size[1],
        "total_facts": len(cpg.facts),
    })


def _handle_clear() -> str:
    """Clear the world model."""
    global _WORLD_MODEL
    from agel_comp.cpg import CausalProgramGraph
    _WORLD_MODEL = CausalProgramGraph()

    cpg_path = _get_agel_home() / "world_model.json"
    if cpg_path.exists():
        cpg_path.unlink()

    return json.dumps({"ok": True, "message": "World model cleared"})


def check_requirements() -> bool:
    """AGEL-Comp is always available — no API keys needed."""
    return True


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

from tools.registry import registry

registry.register(
    name="agel_comp",
    toolset="agel",
    schema=AGEL_COMP_SCHEMA,
    handler=lambda args, **kw: agel_comp_tool(
        action=args.get("action", "status"),
        head=args.get("head"),
        body=args.get("body"),
        source=args.get("source", "user"),
        facts=args.get("facts"),
        description_text=args.get("description_text"),
        feedback=args.get("feedback"),
        state=args.get("state"),
        action_taken=args.get("action_taken"),
        quest_id=args.get("quest_id"),
        task_id=kw.get("task_id"),
    ),
    check_fn=check_requirements,
    emoji="🧠",
)
