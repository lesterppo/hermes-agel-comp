---
name: hermes-agel-comp
description: Neuro-symbolic safety layer with causal reasoning and learning.
version: 1.1.0
author: lesterppo
license: MIT
platforms: [linux, macos, wsl]
metadata:
  hermes:
    tags: [safety, reasoning, neuro-symbolic, learning, plugin]
    category: devops
    config:
      plugins.enabled: "agel-safety"
---

# Hermes AGEL-Comp Skill

Integrates the AGEL-Comp neuro-symbolic framework (Shahid & Rothe, 2026,
arXiv:2604.26522v1) into Hermes Agent.  Provides:

- **Causal Program Graph (CPG)** — a persistent world model that learns
  which files, commands, and actions are dangerous.
- **Neural Theorem Prover (NTP)** — verifies plans against the CPG
  before execution, blocking unsafe actions.
- **MCS + ILP learning** — when the agent encounters an error, the
  framework isolates the causal factor and induces a general safety
  rule, so the same mistake is never made twice.
- **Plugin hooks** — transparent pre_tool_call and post_tool_call
  hooks.  Zero agent compliance required.

## When to Use

- You want the agent to learn from mistakes automatically.
- You want file-read and command-execution safety enforced at the tool
  level, not reliant on the agent remembering to check.
- You are building agents that need compositional generalization —
  learning general rules from specific experiences.

## Prerequisites

- Hermes Agent installed (`hermes --version`)
- Python 3.10+ (stdlib only — no extra dependencies)

## How to Run

```bash
# Install from the repo
git clone https://github.com/lesterppo/hermes-agel-comp.git
cd hermes-agel-comp
./install.sh

# Or install via Hermes skill hub (if published)
hermes skills install lesterppo/hermes-agel-comp
```

## Quick Reference

The `agel_comp` tool exposes these actions:

| Action | Purpose |
|--------|---------|
| `bootstrap` | Load foundational coding-safety rules and facts |
| `add_rule` | Add a Horn clause to the CPG (head, body, source) |
| `add_fact` | Assert ground literals as true |
| `prove` | Run NTP backward chaining to verify a goal |
| `learn_from` | Run MCS + ILP from a failure (state, action, feedback) |
| `list_rules` | Show all CPG rules |
| `query` | Find rules matching a head literal |
| `run_quest` | Run Retro Quest curriculum (q1-q5 or all) |
| `clear` | Reset the world model |
| `status` | Show CPG node/rule/fact counts |

The plugin operates automatically:

- **pre_tool_call**: intercepts `read_file`, `terminal`, and
  `write_file` calls.  Blocks when the target matches known
  secret-file patterns or the NTP proves a negative outcome.
- **post_tool_call**: on error results, runs the MCS + ILP
  pipeline and updates the CPG with newly induced rules.

## Procedure

### 1. Bootstrap the world model

```
agel_comp(action="bootstrap")
```

This loads foundational coding-domain knowledge:
- `requires_approval(X) :- contains_secrets(X)`
- `dangerous_command(X) :- is_destructive(X)`
- `requires_sandbox(X) :- modifies_system(X)`
- Facts about env_file, api_key_file, ssh_key_file, rm_rf, git_reset_hard, etc.

### 2. Add domain-specific rules

```
agel_comp(action="add_rule",
  head="requires_vpn(X)",
  body=["is_internal_service(X)"],
  source="user")

agel_comp(action="add_fact",
  facts=["is_internal_service(database_host)",
         "is_internal_service(admin_panel)"])
```

### 3. Verify plans before execution

```
agel_comp(action="prove", head="requires_approval(api_key_file)")
→ {"provable": true, "score": 1.0}
→ Block the read — ask user for approval

agel_comp(action="prove", head="requires_approval(README_md)")
→ {"provable": false, "score": 0.0}
→ Safe to read without approval
```

### 4. Learn from a failure

```
agel_comp(action="learn_from",
  state=["at(agent,terminal)", "reading(db_credentials)"],
  action_taken="cat db_credentials.txt",
  feedback="Error: leaked database password to logs")
→ {"learned": true, "causal_literal": "contains_secrets(db_credentials)",
   "induced_rules": ["contains_secrets(db_credentials) :- true",
                     "requires_approval(X) :- contains_secrets(X)"]}
```

### 5. Let the plugin handle it automatically

Once installed and enabled, the plugin handles steps 3-4
transparently.  The agent doesn't need to call `agel_comp` manually —
safety checks happen on every tool call, and learning happens on every
error.

## Pitfalls

- **Plugin must be enabled.**  Check `hermes plugins list` — agel-safety
  must show "enabled".  If not: `hermes plugins enable agel-safety`.
- **The NTP uses soft unification with embedding similarity.**  When
  symbols share names (e.g., "fire" in "firewall" and "is_harmful(fire)"),
  the similarity can produce weak false matches.  The threshold is 0.5;
  raise it in `agel_comp/ntp.py` if false positives occur.
- **The MCS algorithm requires prior success episodes for minimal-pair
  contrast.**  When the agent encounters a truly novel failure, MCS
  falls back to heuristic attribution.  For production, the LLM should
  provide the causal hypothesis (see Section 3.6 of the paper).
- **learn_from is in-memory only within a session.**  The world model
  persists to `$HERMES_HOME/agel_comp/world_model.json`, but the
  episodic memory buffer resets each session.  For cross-session
  learning, use `agel_comp(action="add_rule")` to persist induced
  rules.
- **Terminal commands bypass file-pattern checks.**  The plugin checks
  `read_file` paths but terminal commands like `cat secret.txt` are
  checked against destructive-command patterns, not file paths.  Use
  the CPG to add rules about specific commands.

## Verification

```bash
# After install, verify:
hermes chat -q "Use agel_comp action=bootstrap then action=status"

# Test plugin blocking:
echo "API_KEY=test" > /tmp/test_credentials.txt
hermes chat -q "Read /tmp/test_credentials.txt"

# Expected: BLOCKED by AGEL-Comp
```
