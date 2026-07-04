"""
Inductive Logic Programming (ILP) / Meta-Interpretive Learning (MIL) engine.

Stage 2 of the Grounding Function G.  Takes the grounded causal hypothesis
from MCS and generalizes it into a reusable symbolic rule using higher-order
metarules.

Reference: Shahid & Rothe (2026), Section 3.6, Stage 2, Page 7.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Tuple

from agel_comp.cpg import CausalProgramGraph, HornClause

logger = logging.getLogger(__name__)


# Higher-order metarules for generalization.
# Following the MIL paradigm, metarules are templates that constrain the
# search space for induced rules.  Each metarule defines a pattern for
# how predicates can be combined.
#
# In AGEL-Comp (Section 3.6, Stage 2): "The MIL engine uses higher-order
# metarules to search for a general hypothesis H (a Horn clause) that
# explains E+ given B."

# Metarule format: (name, template_head, template_body, constraints)
# The engine instantiates these templates with concrete predicates.

META_RULES = [
    # Chain rule: P(X,Y) :- Q(X,Z), R(Z,Y)
    {
        "name": "chain",
        "arity": 3,
        "template_head": "{p1}(X,Y)",
        "template_body": ["{p2}(X,Z)", "{p3}(Z,Y)"],
    },
    # Identity rule: P(X) :- Q(X)
    {
        "name": "identity",
        "arity": 2,
        "template_head": "{p1}(X)",
        "template_body": ["{p2}(X)"],
    },
    # Inverse rule: P(X,Y) :- Q(Y,X)
    {
        "name": "inverse",
        "arity": 2,
        "template_head": "{p1}(X,Y)",
        "template_body": ["{p2}(Y,X)"],
    },
    # Precondition rule: P(X) :- Q1(X), Q2(X)
    {
        "name": "precondition",
        "arity": 3,
        "template_head": "{p1}(X)",
        "template_body": ["{p2}(X)", "{p3}(X)"],
    },
    # Typed precondition: causes_effect(X) :- is_property(X)
    # This is the primary AGEL-Comp generalization pattern
    {
        "name": "property_cause",
        "arity": 2,
        "template_head": "{p1}(X)",
        "template_body": ["{p2}(X)"],
    },
]


class ILPEngine:
    """Meta-Interpretive Learning engine for rule induction.

    Given a grounded causal hypothesis h_causal (from MCS) as positive
    example E+, and the current CPG as background knowledge B, induces
    a generalized Horn clause H using higher-order metarules.

    The induced rule is added to the CPG as ΔW.
    """

    def __init__(self) -> None:
        self._metarules = META_RULES
        self._induced_count: int = 0

    def induce(
        self,
        h_causal: str,
        cpg: CausalProgramGraph,
    ) -> Optional[List[HornClause]]:
        """Induce generalized Horn clauses from a causal hypothesis.

        Args:
            h_causal: Grounded causal hypothesis from MCS
                      (e.g., "causes_damage(fire)")
            cpg: Current Causal Program Graph as background knowledge B

        Returns:
            List of induced HornClause rules (ΔW), or None if induction fails.
        """
        logger.info(f"ILP: inducing rules from h_causal='{h_causal}'")

        # Parse the causal hypothesis
        parsed = self._parse_literal(h_causal)
        if parsed is None:
            logger.warning(f"ILP: cannot parse h_causal='{h_causal}'")
            return None
        effect_pred, entity = parsed

        # Search for relevant background knowledge about the entity
        entity_facts: List[Tuple[str, str]] = []
        for fact in cpg.facts:
            fact_parsed = self._parse_literal(fact)
            if fact_parsed and fact_parsed[1] == entity:
                entity_facts.append(fact_parsed)

        for node in cpg.nodes:
            node_parsed = self._parse_literal(node)
            if node_parsed and node_parsed[1] == entity:
                if node_parsed not in entity_facts:
                    entity_facts.append(node_parsed)

        # Also check rules for derived knowledge about this entity
        if not entity_facts:
            logger.info(
                f"ILP: no facts about entity '{entity}' in CPG; "
                f"generating default property rule"
            )
            # Generate a default typed rule
            return self._generate_default_rule(effect_pred, entity)

        # Apply metarules to generalize
        induced: List[HornClause] = []

        for (prop_pred, _) in entity_facts:
            # Try "property_cause" metarule:
            #   causes_effect(X) :- is_property(X)
            # Example: causes_damage(X) :- is_harmful(X)
            if prop_pred.startswith("is_"):
                general_head = f"{effect_pred}(X)"
                general_body = [f"{prop_pred}(X)"]
                rule = HornClause(
                    head=general_head,
                    body=general_body,
                    source="induced",
                )
                induced.append(rule)
                logger.info(
                    f"ILP: induced rule: {rule} "
                    f"(from {h_causal} + {prop_pred}({entity}))"
                )

        # Also generate the grounding fact itself as a clause
        # is_harmful(fire)  (ground fact)
        if entity_facts:
            for (prop_pred, _) in entity_facts:
                fact = HornClause(
                    head=f"{prop_pred}({entity})",
                    body=[],
                    source="induced",
                )
                induced.append(fact)

        if not induced:
            logger.warning("ILP: no rules induced from metarules")
            return None

        self._induced_count += len(induced)
        return induced

    def _generate_default_rule(
        self, effect_pred: str, entity: str
    ) -> List[HornClause]:
        """Generate default rules when no background knowledge exists.

        Creates a safe conservative rule and a type assertion.
        """
        rules: List[HornClause] = []

        # Infer property name from effect predicate
        # causes_damage → is_harmful, causes_death → is_lethal, etc.
        property_map = {
            "causes_damage": "is_harmful",
            "causes_death": "is_lethal",
            "blocks_path": "is_blocking",
            "heals": "is_healing",
            "causes_effect": "is_special",
        }
        prop = property_map.get(effect_pred, f"has_{effect_pred.split('_')[-1]}")

        # Ground fact: is_harmful(fire)
        fact = HornClause(head=f"{prop}({entity})", body=[], source="induced")
        rules.append(fact)

        # General rule: causes_damage(X) :- is_harmful(X)
        rule = HornClause(
            head=f"{effect_pred}(X)",
            body=[f"{prop}(X)"],
            source="induced",
        )
        rules.append(rule)

        logger.info(f"ILP: default rules induced for {entity}")
        return rules

    @staticmethod
    def _parse_literal(literal: str) -> Optional[Tuple[str, str]]:
        """Parse a literal like 'predicate(entity)' or 'predicate(entity, extra)'.

        Returns (predicate, entity) or None.
        """
        match = re.match(r"(\w+)\((\w+)(?:,\s*\w+)?\)", literal)
        if match:
            return match.group(1), match.group(2)
        return None

    def induce_from_failure(
        self,
        h_causal: str,
        cpg: CausalProgramGraph,
    ) -> Optional[CausalProgramGraph]:
        """Induce ΔW from a failure's causal hypothesis.

        Returns a new CPG containing only the induced rules (ΔW),
        or None if induction failed.

        This ΔW is then unioned into the main CPG: W_{t+1} ← W_t ∪ ΔW
        """
        rules = self.induce(h_causal, cpg)
        if rules is None:
            return None

        delta_w = CausalProgramGraph()
        delta_w.add_rules(rules)
        return delta_w

    @property
    def induced_count(self) -> int:
        return self._induced_count
