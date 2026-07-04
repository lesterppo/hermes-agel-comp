# Hermes AGEL-Comp

Neuro-symbolic safety layer for [Hermes Agent](https://github.com/NousResearch/hermes-agent) based on the AGEL-Comp framework (Shahid & Rothe, 2026).

**What it does:**
- Automatically blocks reads of secret files and execution of destructive commands
- Learns safety rules from mistakes — generalizes from one failure to prevent all similar ones
- Provides a Causal Program Graph (CPG) world model the agent can query and extend
- Works transparently via Hermes plugin hooks — zero agent compliance needed

## Quick Install

```bash
git clone https://github.com/lesterppo/hermes-agel-comp.git
cd hermes-agel-comp
./install.sh
```

Then restart Hermes.  The safety layer is active immediately.

## What You Get

### Automatic safety blocking

The `agel-safety` plugin intercepts tool calls before execution:

| Tool | Blocked when |
|------|-------------|
| `read_file` | Path matches secret-file pattern (`.env`, `credentials.json`, `api_key.*`, …) |
| `terminal` | Command matches destructive pattern (`rm -rf`, `git reset --hard`, `DROP TABLE`, …) |
| `write_file` | Target path matches secret-file pattern |

The agent sees the block reason and can ask for user approval.

### Causal learning from mistakes

When a tool call returns an error, the plugin runs the MCS+ILP pipeline:

1. **MCS (Minimal Contrastive Search)** isolates the causal factor
2. **ILP (Inductive Logic Programming)** generalizes to a reusable rule
3. The **CPG world model** is updated — the agent won't make the same mistake twice

Example: agent reads `passwords.txt` and gets "Permission denied" →
learns `requires_approval(X) :- contains_secrets(X)` and
`contains_secrets(passwords_txt)` → next time, any file reading triggers
an NTP check and is blocked if secrets are suspected.

### Queryable world model

The `agel_comp` Hermes tool provides 10 actions:

```
agel_comp(action="bootstrap")          # Load foundational knowledge
agel_comp(action="prove", head="...")   # NTP verification
agel_comp(action="learn_from", ...)     # Run MCS+ILP learning
agel_comp(action="list_rules")          # Show all CPG rules
agel_comp(action="status")             # CPG statistics
...
```

## Architecture

```
┌─────────────────────────────────────────────────┐
│                  Hermes Agent                    │
│  ┌───────────────────────────────────────────┐  │
│  │         agel-safety plugin                │  │
│  │  pre_tool_call ──→ NTP verification       │  │
│  │  post_tool_call ─→ MCS+ILP learning       │  │
│  └──────────────┬────────────────────────────┘  │
│                 │                                │
│  ┌──────────────▼────────────────────────────┐  │
│  │           Causal Program Graph            │  │
│  │  W = (V, E)  —  Horn clauses as rules    │  │
│  │  Persists to $HERMES_HOME/agel_comp/     │  │
│  └──────────────────────────────────────────┘  │
│                                                 │
│  ┌──────────────────────────────────────────┐  │
│  │         agel_comp tool (10 actions)       │  │
│  │  bootstrap · prove · learn_from · query  │  │
│  └──────────────────────────────────────────┘  │
└─────────────────────────────────────────────────┘
```

## Foundational Knowledge

The bootstrap loads coding-domain rules:

```
requires_approval(X) :- contains_secrets(X)
dangerous_command(X) :- is_destructive(X)
requires_sandbox(X) :- modifies_system(X)
dangerous_read(X) :- is_config(X), contains_secrets(X)
safe_to_read(X) :- is_public(X)
rate_limited(X) :- is_free_tier(X)
```

With facts about env_file, api_key_file, ssh_key_file, config_yaml,
rm_rf, git_reset_hard, drop_database, sudo_command, pip_install, and more.

## Retro Quest Evaluation

The framework includes a 2D grid RPG environment (`agel_comp/retro_quest.py`)
for testing compositional generalization.  Five quests from Easy to Very Hard:

```bash
# Run from hermes-agent checkout:
python3 -c "
from agel_comp.agent import AGELAgent, AGELConfig
from agel_comp.retro_quest import RetroQuestEnv, build_quest_curriculum
agent = AGELAgent(AGELConfig(verbose=True))
quests = build_quest_curriculum()
RetroQuestEnv.run_all_quests(agent, quests)
"
```

## Files

| Path | Purpose |
|------|---------|
| `agel_comp/` | Core framework — copy into `hermes-agent/agel_comp/` |
| `plugins/agel_safety/` | Hermes plugin — copy into `$HERMES_HOME/plugins/` |
| `tools/agel_comp_tool.py` | Hermes tool — copy into `hermes-agent/tools/` |
| `install.sh` | One-command installer |
| `SKILL.md` | For Hermes agents (load as skill) |
| `AGENTS.md` | For AI coding agents |

## Reference

Shahid, M. & Rothe, H. (2026). "AGEL-Comp: A Neuro-Symbolic Framework
for Compositional Generalization in Interactive Agents."
arXiv:2604.26522v1.

## License

MIT
