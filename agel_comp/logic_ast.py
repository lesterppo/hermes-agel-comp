"""
First-Order Logic AST for AGEL-Comp.

Properly represents predicates, terms, constants, and variables
with an explicit Abstract Syntax Tree rather than raw strings.

Reference: Shahid & Rothe (2026) — the CPG uses grounded predicates
and universally-quantified variables in Horn clauses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Optional, Tuple


@dataclass(frozen=True, order=True)
class Term:
    """Abstract base for logical terms."""
    pass


@dataclass(frozen=True, order=True)
class Variable(Term):
    """A universally-quantified variable (by convention, uppercase first)."""
    name: str

    def __repr__(self) -> str:
        return self.name


@dataclass(frozen=True, order=True)
class Constant(Term):
    """A ground constant (lowercase or specific entity)."""
    name: str

    def __repr__(self) -> str:
        return self.name


@dataclass(frozen=True, order=True)
class Predicate:
    """A first-order predicate p(t1, t2, ..., tn).

    Example: causes_damage(fire)  → Predicate("causes_damage", [Constant("fire")])
             causes_damage(X)     → Predicate("causes_damage", [Variable("X")])
    """
    name: str
    terms: List[Term] = field(default_factory=list)

    def __repr__(self) -> str:
        args = ", ".join(str(t) for t in self.terms)
        return f"{self.name}({args})"

    @property
    def arity(self) -> int:
        return len(self.terms)

    def is_ground(self) -> bool:
        """True when all terms are Constants (no variables)."""
        return all(isinstance(t, Constant) for t in self.terms)

    def variables(self) -> FrozenSet[Variable]:
        """Return the set of variables appearing in this predicate."""
        return frozenset(t for t in self.terms if isinstance(t, Variable))

    @classmethod
    def parse(cls, s: str) -> "Predicate":
        """Parse a string like 'predicate(arg1, arg2)' into a Predicate.

        Uppercase-first arguments become Variables, others become Constants.
        """
        import re
        match = re.match(r"(\w+)\(([^)]*)\)", s)
        if not match:
            raise ValueError(f"Cannot parse predicate: {s}")
        name = match.group(1)
        args_str = match.group(2)
        terms: List[Term] = []
        if args_str.strip():
            for arg in args_str.split(","):
                arg = arg.strip()
                if arg and arg[0].isupper():
                    terms.append(Variable(arg))
                else:
                    terms.append(Constant(arg))
        return cls(name=name, terms=terms)

    def substitute(self, subst: Dict[Variable, Term]) -> "Predicate":
        """Apply substitutions to this predicate's terms."""
        new_terms = [subst.get(t, t) if isinstance(t, Variable) else t
                     for t in self.terms]
        return Predicate(name=self.name, terms=new_terms)

    def to_string(self) -> str:
        return repr(self)


@dataclass(frozen=True, order=True)
class HornClauseAST:
    """A Horn clause: head ← body1, body2, ..., bodyN.

    Internally uses Predicate AST nodes rather than strings.
    """

    head: Predicate
    body: List[Predicate] = field(default_factory=list)
    source: str = "unknown"  # "foundational" | "induced" | "user"

    def __repr__(self) -> str:
        body_str = ", ".join(str(b) for b in self.body) if self.body else "true"
        return f"{self.head} :- {body_str}"

    def to_dict(self) -> Dict:
        return {
            "head": repr(self.head),
            "body": [repr(b) for b in self.body],
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "HornClauseAST":
        return cls(
            head=Predicate.parse(d["head"]),
            body=[Predicate.parse(b) for b in d["body"]],
            source=d.get("source", "unknown"),
        )

    @classmethod
    def from_strings(cls, head: str, body: List[str],
                    source: str = "unknown") -> "HornClauseAST":
        """Convenience constructor from string representation."""
        return cls(
            head=Predicate.parse(head),
            body=[Predicate.parse(b) for b in body],
            source=source,
        )

    @property
    def body_set(self) -> FrozenSet[Predicate]:
        return frozenset(self.body)

    def to_ground_fact(self) -> Optional[Predicate]:
        """If this clause is a ground fact (empty body), return the head."""
        if not self.body:
            return self.head
        return None


# ---------------------------------------------------------------------------
# Substitution and Unification
# ---------------------------------------------------------------------------


Substitution = Dict[Variable, Term]
"""A substitution maps variables to terms."""


def compose_substitutions(
    s1: Substitution, s2: Substitution
) -> Substitution:
    """Compose two substitutions: apply s1, then s2."""
    result = dict(s1)
    for var, term in s2.items():
        result[var] = apply_substitution(term, s1)
    return result


def apply_substitution(term: Term, subst: Substitution) -> Term:
    """Apply a substitution to a single term."""
    if isinstance(term, Variable) and term in subst:
        return apply_substitution(subst[term], subst)
    return term


def unify(
    pred1: Predicate, pred2: Predicate
) -> Optional[Substitution]:
    """Attempt to unify two predicates.

    Returns a most general unifier (MGU) if one exists, or None.

    Variables (uppercase-first) can match anything; constants must match exactly.
    pred2 is treated as the pattern (rule head with variables), pred1 as the goal.

    Example:
        unify(Predicate("p", [Constant("a")]), Predicate("p", [Variable("X")]))
        → {Variable("X"): Constant("a")}
    """
    if pred1.name != pred2.name:
        return None
    if pred1.arity != pred2.arity:
        return None

    subst: Substitution = {}

    for t1, t2 in zip(pred1.terms, pred2.terms):
        if isinstance(t2, Variable):
            # t2 is a variable — bind it
            if t2 in subst:
                # Already bound — must match
                if subst[t2] != t1:
                    return None  # occurs check simplified
            else:
                subst[t2] = t1
        elif isinstance(t2, Constant):
            if isinstance(t1, Variable):
                subst[t1] = t2
            elif t1 != t2:
                return None
        elif isinstance(t1, Variable):
            subst[t1] = t2

    return subst


def soft_unify(
    pred1: Predicate,
    pred2: Predicate,
    embedding_similarity: Optional[Callable[[str, str], float]] = None,
) -> Tuple[float, Optional[Substitution]]:
    """Soft unification with embedding-based similarity for constants.

    Returns (score, substitution).  score is in [0, 1].

    When embedding_similarity is None, falls back to exact match.
    """
    if pred1.name != pred2.name:
        return 0.0, None
    if pred1.arity != pred2.arity:
        return 0.0, None

    subst: Substitution = {}
    scores: List[float] = []

    for t1, t2 in zip(pred1.terms, pred2.terms):
        if isinstance(t2, Variable):
            if t2 in subst:
                if subst[t2] != t1:
                    return 0.0, None
            else:
                subst[t2] = t1
            scores.append(1.0)
        elif isinstance(t2, Constant):
            if isinstance(t1, Constant):
                if t1 == t2:
                    scores.append(1.0)
                elif embedding_similarity:
                    scores.append(embedding_similarity(str(t1), str(t2)))
                else:
                    scores.append(0.0)
            elif isinstance(t1, Variable):
                subst[t1] = t2
                scores.append(1.0)
        elif isinstance(t1, Variable):
            subst[t1] = t2
            scores.append(1.0)

    avg_score = sum(scores) / len(scores) if scores else 1.0
    return avg_score, subst
