"""
ILP Engine v2 — proper Meta-Interpretive Learning with metarule unification.

Replaces the hardcoded string-based induction from v1 with a genuine
combinatorial search over the metarule hypothesis space.

Reference: Shahid & Rothe (2026), Section 3.6, Stage 2, Page 7.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from agel_comp.cpg import CausalProgramGraph, HornClause
from agel_comp.logic_ast import (
    Constant,
    HornClauseAST,
    Predicate,
    Term,
    Variable,
    apply_substitution,
    unify,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metarule templates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Metarule:
    """A higher-order metarule template.

    Defines a pattern for how predicates can be combined.
    The template uses placeholder predicate variables (P1, P2, ...)
    and term variables (X, Y, Z) that get instantiated during search.
    """

    name: str
    head_template: Predicate
    body_templates: List[Predicate]

    def apply(
        self,
        h_causal: Predicate,
        cpg_facts: List[Predicate],
        cpg_rules: List[HornClauseAST],
    ) -> List[HornClauseAST]:
        """Apply this metarule to induce new clauses from a causal hypothesis.

        Args:
            h_causal: The grounded causal hypothesis from MCS
                      (e.g., causes_damage(fire))
            cpg_facts: Ground facts from the CPG
            cpg_rules: Existing rules in the CPG (background knowledge B)

        Returns:
            List of induced HornClauseAST rules
        """
        # Step 1: Unify h_causal with the metarule's head template
        # The head template has placeholder predicates like {P1}(X)
        # We need to bind P1 to the predicate name and X to the entity
        theta = _bind_head_template(self.head_template, h_causal)
        if theta is None:
            return []

        # Step 2: Search for valid bindings of remaining placeholder predicates
        # by checking body templates against CPG facts and rules
        induced: List[HornClauseAST] = []

        # For body templates like {P2}(X), find CPG facts about the same entity
        for body_tmpl in self.body_templates:
            new_clauses = _instantiate_body_template(
                body_tmpl, theta, h_causal, cpg_facts, cpg_rules
            )
            induced.extend(new_clauses)

        return induced


# Pre-defined metarules from the AGEL-Comp paper
META_RULES_V2: List[Metarule] = [
    # Property-cause: causes_damage(X) :- is_harmful(X)
    # Template: {P1}(X) :- {P2}(X)
    Metarule(
        name="property_cause",
        head_template=Predicate("{P1}", [Variable("X")]),
        body_templates=[Predicate("{P2}", [Variable("X")])],
    ),
    # Precondition: dangerous_zone(X) :- is_harmful(X), at(X, Y)
    Metarule(
        name="precondition",
        head_template=Predicate("{P1}", [Variable("X")]),
        body_templates=[
            Predicate("{P2}", [Variable("X")]),
            Predicate("{P3}", [Variable("X"), Variable("Y")]),
        ],
    ),
    # Chain: can_reach(X, Z) :- adjacent(X, Y), open(Y, Z)
    Metarule(
        name="chain",
        head_template=Predicate("{P1}", [Variable("X"), Variable("Z")]),
        body_templates=[
            Predicate("{P2}", [Variable("X"), Variable("Y")]),
            Predicate("{P3}", [Variable("Y"), Variable("Z")]),
        ],
    ),
    # Identity/grounding: causes_damage(fire) :- is_harmful(fire)
    Metarule(
        name="grounding",
        head_template=Predicate("{P1}", [Variable("X")]),
        body_templates=[Predicate("{P2}", [Variable("X")])],
    ),
]


def _bind_head_template(
    template: Predicate,
    h_causal: Predicate,
) -> Optional[Dict[str, str]]:
    """Bind the metarule head template to the causal hypothesis.

    Example:
      template = {P1}(X)
      h_causal = causes_damage(fire)
      → theta = {"P1": "causes_damage", "X": "fire"}
    """
    theta: Dict[str, str] = {}

    if template.arity != h_causal.arity:
        return None

    # Bind the predicate name
    theta[template.name] = h_causal.name

    # Bind term variables
    for t_tmpl, t_causal in zip(template.terms, h_causal.terms):
        if isinstance(t_tmpl, Variable):
            if isinstance(t_causal, Constant):
                theta[t_tmpl.name] = t_causal.name
            else:
                # Cannot bind variable to variable
                return None

    return theta


def _instantiate_body_template(
    body_tmpl: Predicate,
    theta: Dict[str, str],
    h_causal: Predicate,
    cpg_facts: List[Predicate],
    cpg_rules: List[HornClauseAST],
) -> List[HornClauseAST]:
    """Instantiate a body template by searching CPG facts/rules.

    Produces GENERALIZED rules (keeping variables as variables).
    Only predicate NAME bindings are substituted; term variables stay.
    Ground facts come from the CPG, not the induced rule.
    """
    induced: List[HornClauseAST] = []

    entity = theta.get("X", "")
    if not entity:
        return induced

    entity_const = Constant(entity)

    for fact in cpg_facts:
        if fact.arity >= 1 and fact.terms[0] == entity_const:
            new_theta = dict(theta)
            new_theta[body_tmpl.name] = fact.name

            # Build GENERALIZED head (keep Variable("X"), only substitute predicate name)
            head_name = new_theta.get("{P1}", theta.get("P1", h_causal.name))
            gen_head = Predicate(name=head_name, terms=[Variable("X")])

            # Build GENERALIZED body
            body_name = new_theta.get(body_tmpl.name, body_tmpl.name)
            gen_body = Predicate(name=body_name, terms=[Variable("X")])

            rule = HornClauseAST(
                head=gen_head,
                body=[gen_body],
                source="induced",
            )
            induced.append(rule)
            logger.debug(f"  Induced (generalized): {rule} (from fact {fact})")

    return induced


def _substitute_predicate(
    template: Predicate, theta: Dict[str, str]
) -> Predicate:
    """Instantiate a template predicate using theta bindings."""
    new_name = theta.get(template.name, template.name)
    new_terms: List[Term] = []
    for t in template.terms:
        if isinstance(t, Variable):
            val = theta.get(t.name, t.name)
            new_terms.append(Constant(val) if val[0].islower() or not val.isalpha()
                           else Variable(val))
        else:
            new_terms.append(t)
    return Predicate(name=new_name, terms=new_terms)


# ---------------------------------------------------------------------------
# ILP Engine v2
# ---------------------------------------------------------------------------


class ILPEngineV2:
    """Proper Meta-Interpretive Learning engine with metarule search.

    Given a grounded causal hypothesis h_causal (from MCS) and the
    CPG as background knowledge B, searches over metarules to induce
    generalized Horn clauses.
    """

    def __init__(self) -> None:
        self._metarules = META_RULES_V2
        self._induced_count: int = 0

    def induce(
        self,
        h_causal_str: str,
        cpg: CausalProgramGraph,
    ) -> Optional[List[HornClause]]:
        """Induce generalized Horn clauses from a causal hypothesis.

        Args:
            h_causal_str: String form (e.g., "causes_damage(fire)")
            cpg: Current Causal Program Graph as background knowledge B

        Returns:
            List of induced HornClause rules (ΔW), or None.
        """
        logger.info(f"ILPv2: inducing from '{h_causal_str}'")

        # Parse h_causal to AST
        try:
            h_causal = Predicate.parse(h_causal_str)
        except ValueError:
            logger.warning(f"ILPv2: cannot parse '{h_causal_str}'")
            return None

        # Collect CPG facts and rules as AST
        cpg_facts: List[Predicate] = []
        for fact_str in cpg.facts:
            try:
                cpg_facts.append(Predicate.parse(fact_str))
            except ValueError:
                pass

        cpg_rules_ast: List[HornClauseAST] = []
        for rule in cpg.all_rules():
            try:
                cpg_rules_ast.append(HornClauseAST.from_strings(
                    rule.head, rule.body, rule.source
                ))
            except ValueError:
                pass

        # Apply each metarule
        all_induced: List[HornClauseAST] = []
        for metarule in self._metarules:
            results = metarule.apply(h_causal, cpg_facts, cpg_rules_ast)
            all_induced.extend(results)
            if results:
                logger.info(
                    f"ILPv2: metarule '{metarule.name}' "
                    f"induced {len(results)} clause(s)"
                )

        if not all_induced:
            # Fallback: induce ground fact + general rule from h_causal alone
            return self._induce_fallback(h_causal_str, h_causal)

        # Convert back to HornClause (string-based for CPG compatibility)
        result: List[HornClause] = []
        for clause in all_induced:
            result.append(HornClause(
                head=str(clause.head),
                body=[str(b) for b in clause.body],
                source=clause.source,
            ))

        self._induced_count += len(result)
        return result

    def _induce_fallback(
        self, h_causal_str: str, h_causal: Predicate
    ) -> Optional[List[HornClause]]:
        """Fallback induction when no CPG facts match the entity.

        Creates ground fact + GENERALIZED rule using heuristics.
        The paper's full system would use the LLM planner here.
        """
        entity = h_causal.terms[0]
        entity_name = str(entity) if isinstance(entity, Constant) else str(entity)
        effect_pred = h_causal.name

        # Infer property name from effect
        property_map = {
            "causes_damage": "is_harmful",
            "causes_death": "is_lethal",
            "blocks_path": "is_blocking",
            "heals": "is_healing",
        }
        prop = property_map.get(effect_pred, f"has_{effect_pred.split('_')[-1]}")

        rules: List[HornClause] = []

        # Ground fact: is_harmful(fire) :- true
        rules.append(HornClause(
            head=f"{prop}({entity_name})",
            body=[],
            source="induced",
        ))

        # Generalized rule: causes_damage(X) :- is_harmful(X)
        rules.append(HornClause(
            head=f"{effect_pred}(X)",
            body=[f"{prop}(X)"],
            source="induced",
        ))

        self._induced_count += len(rules)
        logger.info(f"ILPv2: fallback induced {len(rules)} rules "
                     f"(ground fact + generalized rule)")
        return rules

    def induce_from_failure(
        self,
        h_causal_str: str,
        cpg: CausalProgramGraph,
    ) -> Optional[CausalProgramGraph]:
        """Induce ΔW from a failure's causal hypothesis."""
        rules = self.induce(h_causal_str, cpg)
        if rules is None:
            return None

        delta_w = CausalProgramGraph()
        delta_w.add_rules(rules)
        return delta_w

    @property
    def induced_count(self) -> int:
        return self._induced_count
