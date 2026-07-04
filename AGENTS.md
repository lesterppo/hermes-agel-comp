# AGENTS.md — Hermes AGEL-Comp Development Guide

Instructions for AI coding agents working on the hermes-agel-comp codebase.

## What This Is

A neuro-symbolic safety framework for Hermes Agent based on Shahid & Rothe
(2026): "AGEL-Comp: A Neuro-Symbolic Framework for Compositional
Generalization in Interactive Agents" (arXiv:2604.26522v1).

Integrates three core components into Hermes:

- **Causal Program Graph (CPG)** — `agel_comp/cpg.py`: directed hypergraph
  world model W = (V, E) where nodes are grounded predicates and hyperedges
  are Horn clauses.
- **Neural Theorem Prover (NTP)** — `agel_comp/ntp.py`: differentiable
  backward-chaining verifier with symbol embeddings and two-phase training.
- **MCS + ILP pipeline** — `agel_comp/mcs.py` + `agel_comp/ilp_v2.py`:
  Minimal Contrastive Search for causal attribution and Meta-Interpretive
  Learning for generalised rule induction.

## Project Layout

```
hermes-agel-comp/
├── agel_comp/               # Core framework (copy into hermes-agent/agel_comp/)
│   ├── __init__.py           # Public API
│   ├── cpg.py                # CausalProgramGraph + HornClause
│   ├── logic_ast.py          # Predicate/Constant/Variable AST + unification
│   ├── episodic_memory.py    # Episode buffer e = (St, At, Ft)
│   ├── mcs.py                # MinimalContrastiveSearch
│   ├── ilp.py                # Original ILPEngine (string-based, compat)
│   ├── ilp_v2.py             # ILPEngineV2 with proper metarule search
│   ├── ntp.py                # NeuralTheoremProver with soft unification
│   ├── agent.py              # AGELAgent — Algorithm 1 loop
│   └── retro_quest.py        # 2D grid RPG evaluation environment
├── plugins/agel_safety/      # Hermes plugin (copy into $HERMES_HOME/plugins/)
│   ├── plugin.yaml           # Manifest: hooks pre_tool_call, post_tool_call
│   └── __init__.py           # Hook implementations + pattern matching
├── tools/
│   └── agel_comp_tool.py     # Hermes tool schema + handler
├── install.sh                # One-command installer
├── SKILL.md                  # For Hermes agents (skill format)
├── AGENTS.md                 # This file
└── README.md                 # For humans
```

## Adding a New Safety Rule

1. Determine the Horn clause pattern (e.g., `requires_vpn(X) :- is_internal(X)`).
2. Add it via the tool or directly to the CPG:
   ```python
   from agel_comp.cpg import HornClause
   cpg.add_rule(HornClause("requires_vpn(X)", ["is_internal(X)"], "foundational"))
   cpg.add_fact("is_internal(database_host)")
   ```
3. If it should be in the default bootstrap, add to
   `tools/agel_comp_tool.py:_handle_bootstrap()`.

## Adding a File Pattern

1. Add to `_SECRET_FILE_PATTERNS` in `plugins/agel_safety/__init__.py`.
2. Patterns are Python regexes matched against the basename with
   `re.match(pattern, basename, re.IGNORECASE)`.
3. Keep patterns anchored to the basename — use `.*` for prefix/suffix.

## Adding a Command Pattern

1. Add to `_DESTRUCTIVE_COMMAND_PATTERNS` in
   `plugins/agel_safety/__init__.py`.
2. Patterns are regexes matched against the full command with
   `re.search(pattern, command, re.IGNORECASE)`.

## Key Design Decisions

- **The NTP uses soft unification (cosine similarity) rather than exact
  match.**  This allows semantically similar symbols to match but risks
  false positives.  The threshold is 0.5 in `ntp.py:prove()`.
- **The ILPv2 metarule engine produces GENERALIZED rules** (keeping
  Variables as Variables) while ground facts come from CPG facts.
- **learn_from uses heuristic fallback when MCS fails.**  The paper
  specifies that the LLM planner should provide causal hypotheses;
  our heuristic approximates this until a real LLM call is wired.
- **The CPG persists to `$HERMES_HOME/agel_comp/world_model.json`.**
  Episodic memory is session-local.
- **HornClause uses string representation** for CPG storage
  compatibility, while `logic_ast.py` provides the proper AST for
  ILPv2 metarule search and unification.

## Testing

```bash
# From hermes-agent checkout with agel_comp installed:
python3 -c "
from agel_comp.cpg import CausalProgramGraph, HornClause
from agel_comp.ntp import NeuralTheoremProver

cpg = CausalProgramGraph()
cpg.add_fact('is_harmful(fire)')
cpg.add_rule(HornClause('causes_damage(X)', ['is_harmful(X)']))
ntp = NeuralTheoremProver()
ntp.bootstrap(cpg)
r = ntp.prove('causes_damage(fire)', cpg)
assert r.success, 'NTP proof failed'
print('OK')
"

# Plugin test (requires Hermes):
hermes chat -q "Read /tmp/test_credentials.txt"
# Expected: BLOCKED by AGEL-Comp
```

## Privacy Rule

This is a public repo.  Never commit:
- Hardcoded home directory paths (`/home/...`)
- Personal identifiers, email addresses, API keys
- Paths to personal files or projects

Use `get_hermes_home()` from `hermes_constants` for all Hermes paths.
