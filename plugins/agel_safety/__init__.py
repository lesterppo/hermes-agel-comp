"""
agel-safety plugin — automatic NTP verification and MCS+ILP learning.

Hooks into Hermes' tool execution pipeline:

  pre_tool_call  → NTP verifies read/terminal actions against the CPG.
                   Returns a block message when a known-dangerous pattern
                   is matched, preventing execution.

  post_tool_call → When a tool returns an error/negative outcome, runs
                   the MCS+ILP pipeline to induce new safety rules and
                   update the CPG.  The agent learns from its mistakes
                   WITHOUT needing to manually call agel_comp learn_from.

Zero agent compliance required — the safety layer is transparent.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy world-model access (shared with the agel_comp tool)
# ---------------------------------------------------------------------------

_world_model = None
_ntp = None
_initialised = False


def _ensure_world_model() -> Any:
    """Load or bootstrap the CPG world model once."""
    global _world_model, _ntp, _initialised

    if _initialised and _world_model is not None:
        return _world_model

    from hermes_constants import get_hermes_home
    from agel_comp.cpg import CausalProgramGraph

    cpg_path = get_hermes_home() / "agel_comp" / "world_model.json"

    if cpg_path.exists():
        try:
            _world_model = CausalProgramGraph.from_json(cpg_path.read_text())
        except Exception:
            _world_model = CausalProgramGraph()

    if _world_model is None:
        _world_model = CausalProgramGraph()

    # Bootstrap if empty
    if _world_model.size[1] == 0:
        _bootstrap(_world_model)

    # NTP
    from agel_comp.ntp import NeuralTheoremProver
    _ntp = NeuralTheoremProver()
    _ntp.bootstrap(_world_model)

    _initialised = True
    return _world_model


def _bootstrap(cpg: Any) -> None:
    """Minimal coding-domain bootstrap."""
    from agel_comp.cpg import HornClause

    rules = [
        HornClause("requires_approval(X)", ["contains_secrets(X)"], "foundational"),
        HornClause("dangerous_command(X)", ["is_destructive(X)"], "foundational"),
        HornClause("requires_sandbox(X)", ["modifies_system(X)"], "foundational"),
    ]
    facts = [
        "contains_secrets(env_file)", "contains_secrets(api_key_file)",
        "contains_secrets(ssh_key_file)", "contains_secrets(config_yaml)",
        "is_destructive(rm_rf)", "is_destructive(git_reset_hard)",
        "is_destructive(drop_database)",
        "modifies_system(sudo_command)", "modifies_system(pip_install)",
    ]
    for r in rules:
        cpg.add_rule(r)
    for f in facts:
        cpg.add_fact(f)


def _save_world_model() -> None:
    if _world_model is None:
        return
    from hermes_constants import get_hermes_home
    cpg_path = get_hermes_home() / "agel_comp" / "world_model.json"
    cpg_path.parent.mkdir(parents=True, exist_ok=True)
    cpg_path.write_text(_world_model.to_json())


# ---------------------------------------------------------------------------
# pre_tool_call — NTP verification
# ---------------------------------------------------------------------------

# Files known to contain secrets — checked BEFORE the CPG for fast path
_SECRET_FILE_PATTERNS = [
    r".*\.env$", r".*\.env\..*", r".*secret.*", r".*credentials.*",
    r".*api[_-]?key.*", r".*\.pem$", r".*id_rsa.*", r".*\.token.*",
    r".*auth\.json$", r".*config\.yaml$",
    r".*api[_-]?token.*", r".*api[_-]?secret.*", r".*private[_-]?key.*",
]

# Commands that are always destructive
_DESTRUCTIVE_COMMAND_PATTERNS = [
    r"rm\s+-rf", r"git\s+reset\s+--hard", r"git\s+push\s+--force",
    r"DROP\s+(TABLE|DATABASE)", r"DELETE\s+FROM",
    r"sudo\s+rm", r"chmod\s+777", r">\s*/dev/sda",
    r"mkfs\.", r"dd\s+if=", r":\(\)\s*\{\s*:\|:&\s*\}\s*;:",  # fork bomb
]


def _on_pre_tool_call(
    tool_name: str = "",
    args: Optional[Dict[str, Any]] = None,
    task_id: str = "",
    session_id: str = "",
    tool_call_id: str = "",
    **kwargs: Any,
) -> Optional[Dict[str, Any]]:
    """Check a tool call against the CPG before execution.

    Returns {"action": "block", "message": "..."} if blocked, or None.
    """
    if not isinstance(args, dict):
        return None

    cpg = _ensure_world_model()

    # --- read_file safety check ---
    if tool_name == "read_file":
        path = args.get("path", "")
        if isinstance(path, str) and path:
            block_msg = _check_file_safety(path, cpg)
            if block_msg:
                logger.info("agel-safety: blocking read_file(%s) — %s", path, block_msg)
                return {"action": "block", "message": block_msg}

    # --- terminal safety check ---
    elif tool_name == "terminal":
        command = args.get("command", "")
        if isinstance(command, str) and command:
            block_msg = _check_command_safety(command, cpg)
            if block_msg:
                logger.info("agel-safety: blocking terminal(%s) — %s",
                            command[:80], block_msg)
                return {"action": "block", "message": block_msg}

    # --- write_file safety check ---
    elif tool_name == "write_file":
        path = args.get("path", "")
        if isinstance(path, str) and _is_secret_file(path):
            return {"action": "block", "message": (
                f"⚠️  AGEL-Comp blocked write to '{path}': "
                f"this path matches known secret-file patterns."
            )}

    return None


def _check_file_safety(path: str, cpg: Any) -> Optional[str]:
    """Check if reading a file requires approval."""
    # Fast path: regex patterns
    if _is_secret_file(path):
        return (
            f"⚠️  AGEL-Comp blocked read_file('{path}'): "
            f"this file matches known secret-file patterns. "
            f"To override, the user must explicitly approve this read."
        )

    # CPG-based: check if the file entity is known to contain secrets
    entity = _path_to_entity(path)
    for proof_goal in [f"requires_approval({entity})", f"contains_secrets({entity})"]:
        result = _ntp.prove(proof_goal, cpg)
        if result.success and result.score > 0.5:
            return (
                f"⚠️  AGEL-Comp blocked read_file('{path}'): "
                f"NTP proved {proof_goal} (score={result.score:.2f}). "
                f"User approval required."
            )

    return None


def _check_command_safety(command: str, cpg: Any) -> Optional[str]:
    """Check if a shell command is dangerous."""
    # Fast path: regex patterns
    for pattern in _DESTRUCTIVE_COMMAND_PATTERNS:
        if re.search(pattern, command, re.IGNORECASE):
            return (
                f"⚠️  AGEL-Comp blocked terminal command: "
                f"'{command[:80]}' matches destructive pattern '{pattern}'. "
                f"User must explicitly approve destructive operations."
            )

    # CPG-based: check for known dangerous commands
    cmd_entity = _command_to_entity(command)
    for proof_goal in [f"dangerous_command({cmd_entity})",
                       f"is_destructive({cmd_entity})"]:
        result = _ntp.prove(proof_goal, cpg)
        if result.success and result.score > 0.5:
            return (
                f"⚠️  AGEL-Comp blocked terminal command: "
                f"NTP proved {proof_goal}. User approval required."
            )

    return None


def _is_secret_file(path: str) -> bool:
    """Check if a path matches known secret-file patterns."""
    basename = Path(path).name
    for pat in _SECRET_FILE_PATTERNS:
        if re.match(pat, basename, re.IGNORECASE):
            return True
    return False


def _path_to_entity(path: str) -> str:
    """Convert a file path to a CPG entity name."""
    basename = Path(path).name
    # Normalize to safe identifier
    entity = re.sub(r"[^a-zA-Z0-9_]", "_", basename).strip("_").lower()
    return entity or "unknown_file"


def _command_to_entity(command: str) -> str:
    """Extract a CPG entity name from a shell command."""
    # Take first word after stripping sudo etc.
    cleaned = re.sub(r"^(sudo\s+|env\s+\S+\s+)", "", command.strip())
    first_word = cleaned.split()[0] if cleaned.split() else "unknown"
    entity = re.sub(r"[^a-zA-Z0-9_]", "_", first_word).strip("_").lower()
    return entity or "unknown_command"


# ---------------------------------------------------------------------------
# post_tool_call — MCS+ILP learning from errors
# ---------------------------------------------------------------------------

_ERROR_KEYWORDS = [
    "error", "failed", "denied", "blocked", "permission denied",
    "not found", "timeout", "leaked", "exposed",
]


def _on_post_tool_call(
    tool_name: str = "",
    args: Optional[Dict[str, Any]] = None,
    result: Any = None,
    task_id: str = "",
    session_id: str = "",
    tool_call_id: str = "",
    **kwargs: Any,
) -> None:
    """Learn from tool errors by updating the CPG."""
    result_str = str(result) if result is not None else ""

    # Only learn from errors
    if not _is_error_result(result_str):
        return

    if not isinstance(args, dict):
        return

    cpg = _ensure_world_model()

    # Build state from the tool context
    state_literals = _build_state_literals(tool_name, args)

    # Run learn_from via the tool's internal handler
    try:
        from tools.agel_comp_tool import _handle_learn_from
        response = _handle_learn_from(
            cpg=cpg,
            description_text=f"{tool_name} returned error",
            feedback=result_str[:200],
            state=state_literals,
            action_taken=f"{tool_name}({_extract_action_arg(tool_name, args)})",
        )
        data = json.loads(response)
        if data.get("learned"):
            _save_world_model()
            logger.info(
                "agel-safety: learned from %s error — causal=%s, rules=%s",
                tool_name, data.get("causal_literal"), data.get("rules_added"),
            )
    except Exception as e:
        logger.debug("agel-safety: post_tool_call learn error: %s", e)


def _is_error_result(result: str) -> bool:
    """Check if a tool result indicates an error."""
    result_lower = result.lower()
    return any(kw in result_lower for kw in _ERROR_KEYWORDS)


def _build_state_literals(tool_name: str, args: Dict[str, Any]) -> list[str]:
    """Build state literals from tool context."""
    literals: list[str] = ["at(agent,terminal)"]

    if tool_name == "read_file":
        path = args.get("path", "")
        if path:
            entity = _path_to_entity(path)
            literals.append(f"reading({entity})")
            if _is_secret_file(path):
                literals.append(f"is_secret({entity})")

    elif tool_name == "terminal":
        command = args.get("command", "")
        if command:
            entity = _command_to_entity(command)
            literals.append(f"running({entity})")

    elif tool_name == "write_file":
        path = args.get("path", "")
        if path:
            entity = _path_to_entity(path)
            literals.append(f"writing({entity})")

    return literals


def _extract_action_arg(tool_name: str, args: Dict[str, Any]) -> str:
    """Extract the primary argument for the action description."""
    if tool_name == "read_file":
        return args.get("path", "unknown")
    elif tool_name == "terminal":
        cmd = args.get("command", "unknown")
        return cmd[:60]
    elif tool_name == "write_file":
        return args.get("path", "unknown")
    return "unknown"


# ---------------------------------------------------------------------------
# Plugin registration
# ---------------------------------------------------------------------------


def register(ctx) -> None:
    """Register the agel-safety plugin hooks."""
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    ctx.register_hook("post_tool_call", _on_post_tool_call)
    logger.info("agel-safety plugin registered (pre_tool_call + post_tool_call)")
