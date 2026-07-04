"""
AGEL-Comp: Action-Grounded Experiential Learning for Compositionality

A neuro-symbolic framework for compositional generalization in interactive agents.
Based on Shahid & Rothe (2026): arXiv:2604.26522v1

Core components:
  - CPG (Causal Program Graph): directed hypergraph world model
  - MCS (Minimal Contrastive Search): causal attribution from experience
  - ILP/MIL (Inductive Logic Programming / Meta-Interpretive Learning): rule induction
  - NTP (Neural Theorem Prover): differentiable backward-chaining verification
"""

from agel_comp.cpg import CausalProgramGraph, HornClause
from agel_comp.episodic_memory import EpisodicMemory, Episode
from agel_comp.logic_ast import (
    Constant, HornClauseAST, Predicate, Term, Variable,
    apply_substitution, compose_substitutions, soft_unify, unify,
)
from agel_comp.mcs import MinimalContrastiveSearch, MCSPredictionError
from agel_comp.ilp import ILPEngine  # original for compatibility
from agel_comp.ilp_v2 import ILPEngineV2, Metarule as ILPMetarule, META_RULES_V2
from agel_comp.ntp import NeuralTheoremProver
from agel_comp.agent import AGELAgent, AGELConfig, AGELMetrics
from agel_comp.retro_quest import RetroQuestEnv, build_quest_curriculum

__all__ = [
    # CPG
    "CausalProgramGraph", "HornClause",
    # Logic AST
    "Constant", "HornClauseAST", "Predicate", "Term", "Variable",
    "apply_substitution", "compose_substitutions", "soft_unify", "unify",
    # Memory
    "EpisodicMemory", "Episode",
    # MCS
    "MinimalContrastiveSearch", "MCSPredictionError",
    # ILP
    "ILPEngine", "ILPEngineV2", "ILPMetarule", "META_RULES_V2",
    # NTP
    "NeuralTheoremProver",
    # Agent
    "AGELAgent", "AGELConfig", "AGELMetrics",
    # Environment
    "RetroQuestEnv", "build_quest_curriculum",
]
