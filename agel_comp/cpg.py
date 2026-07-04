"""
Causal Program Graph (CPG) — directed hypergraph world model.

W = (V, E) where:
  - Nodes (V): grounded predicates (e.g., "is_harmful(fire)", "at(agent,loc1)")
  - Hyperedges (E): Horn clauses h ← b1, ..., bn

A hyperedge connects a set of input nodes (clause body) to a single output
node (clause head), modeling a logical or causal dependency.

Reference: Shahid & Rothe (2026), Section 3.2, Page 5.
"""

from __future__ import annotations

import json
import logging
from copy import deepcopy
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class HornClause:
    """A single Horn clause: head ← body1, body2, ..., bodyN.

    Internally head and body entries are strings (grounded or universally-quantified
    predicates such as "is_harmful(fire)" or "is_harmful(X)").
    """

    __slots__ = ("head", "body", "source")

    def __init__(
        self, head: str, body: List[str], source: str = "unknown"
    ) -> None:
        self.head = head
        self.body = list(body)  # defensive copy
        self.source = source  # "foundational" | "induced" | "user"

    def __repr__(self) -> str:
        body_str = ", ".join(self.body) if self.body else "true"
        return f"{self.head} :- {body_str}"

    def to_dict(self) -> Dict:
        return {
            "head": self.head,
            "body": self.body,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "HornClause":
        return cls(head=d["head"], body=d["body"], source=d.get("source", "unknown"))

    def body_set(self) -> FrozenSet[str]:
        return frozenset(self.body)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HornClause):
            return NotImplemented
        return self.head == other.head and self.body_set() == other.body_set()

    def __hash__(self) -> int:
        return hash((self.head, self.body_set()))


class CausalProgramGraph:
    """A directed hypergraph representing the agent's world model.

    Nodes are grounded predicates or concepts.  Hyperedges are Horn clauses
    connecting a set of body nodes to a single head node.  The CPG supports
    hierarchical planning and targeted model revision during learning.
    """

    def __init__(self) -> None:
        self._nodes: Set[str] = set()            # all unique predicate strings
        self._rules: Dict[str, List[HornClause]] = {}  # head -> list of rules
        self._facts: Set[str] = set()             # ground literals asserted true
        self._source_counts: Dict[str, int] = {"foundational": 0, "induced": 0, "user": 0}
        self._rule_set: Set[HornClause] = set()   # deduplication set

    # ------------------------------------------------------------------ nodes

    def add_node(self, node: str) -> None:
        self._nodes.add(node)

    def add_nodes(self, nodes: List[str]) -> None:
        self._nodes.update(nodes)

    @property
    def nodes(self) -> Set[str]:
        return frozenset(self._nodes)  # type: ignore[return-value]

    def has_node(self, name: str) -> bool:
        return name in self._nodes

    # ------------------------------------------------------------------ facts

    def add_fact(self, fact: str) -> None:
        """Assert a ground literal as true (e.g. 'is_harmful(fire)')."""
        self._facts.add(fact)
        self._nodes.add(fact)

    def add_facts(self, facts: List[str]) -> None:
        for f in facts:
            self.add_fact(f)

    @property
    def facts(self) -> Set[str]:
        return frozenset(self._facts)  # type: ignore[return-value]

    def is_fact(self, literal: str) -> bool:
        return literal in self._facts

    # ------------------------------------------------------------------ rules

    def add_rule(self, rule: HornClause) -> bool:
        """Add a Horn clause to the CPG. Returns True if actually added (not duplicate)."""
        if rule in self._rule_set:
            return False  # duplicate

        self._rule_set.add(rule)

        # register all nodes
        self._nodes.add(rule.head)
        self._nodes.update(rule.body)

        # index by head
        self._rules.setdefault(rule.head, []).append(rule)
        self._source_counts[rule.source] = self._source_counts.get(rule.source, 0) + 1
        return True

    def add_rules(self, rules: List[HornClause]) -> None:
        """Add multiple Horn clauses (ΔW)."""
        for r in rules:
            self.add_rule(r)

    def get_rules_for_head(self, head: str) -> List[HornClause]:
        """Return all rules whose head matches `head`."""
        return list(self._rules.get(head, []))

    @property
    def rules(self) -> Dict[str, List[HornClause]]:
        """All rules indexed by head."""
        return {k: list(v) for k, v in self._rules.items()}

    def all_rules(self) -> List[HornClause]:
        """Flat list of all rules."""
        result: List[HornClause] = []
        for rules in self._rules.values():
            result.extend(rules)
        return result

    @property
    def size(self) -> Tuple[int, int]:
        """Return (num_nodes, num_rules)."""
        return len(self._nodes), sum(len(v) for v in self._rules.values())

    # ------------------------------------------------------------- operations

    def union(self, other: "CausalProgramGraph") -> None:
        """Add all nodes and rules from another CPG into this one (W ∪ ΔW)."""
        for node in other._nodes:
            self._nodes.add(node)
        for fact in other._facts:
            self._facts.add(fact)
        for rules in other._rules.values():
            for rule in rules:
                self.add_rule(rule)

    def clone(self) -> "CausalProgramGraph":
        """Deep-copy the entire CPG."""
        cpg = CausalProgramGraph()
        cpg._nodes = set(self._nodes)
        cpg._facts = set(self._facts)
        cpg._source_counts = dict(self._source_counts)
        cpg._rule_set = set(self._rule_set)
        for head, rules in self._rules.items():
            cpg._rules[head] = [deepcopy(r) for r in rules]
        return cpg

    # ------------------------------------------------------------------ io

    def to_dict(self) -> Dict:
        return {
            "nodes": sorted(self._nodes),
            "facts": sorted(self._facts),
            "rules": [r.to_dict() for r in self.all_rules()],
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "CausalProgramGraph":
        cpg = cls()
        for node in d.get("nodes", []):
            cpg._nodes.add(node)
        for fact in d.get("facts", []):
            cpg._facts.add(fact)
        for r_dict in d.get("rules", []):
            cpg.add_rule(HornClause.from_dict(r_dict))
        return cpg

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, s: str) -> "CausalProgramGraph":
        return cls.from_dict(json.loads(s))

    def __repr__(self) -> str:
        n, r = self.size
        return f"CausalProgramGraph(nodes={n}, rules={r})"
