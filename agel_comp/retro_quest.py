"""
Retro Quest — 2D grid-based RPG simulation environment.

Implements the evaluation protocol from Section 5 of Shahid & Rothe (2026).
A top-down grid world with monsters, NPCs, coins, items, and hazards.

The environment is designed to probe compositional generalization:
  - Agents must learn that certain entities are harmful
  - Later quests introduce novel combinations of known primitives
  - Zero-shot generalization is tested without offline training

Grid representation:
  . empty    F fire     C coin     G goblin
  N farmer   S sheep    P pumpkin  A agent (player)
  K key      D door     T treasure

Reference: Shahid & Rothe (2026), Section 5.2, Pages 10-11.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Grid elements
# ---------------------------------------------------------------------------


@dataclass
class Entity:
    """An entity on the grid."""

    kind: str            # "fire", "coin", "goblin", "farmer", etc.
    x: int
    y: int
    properties: Dict[str, Any] = field(default_factory=dict)
    alive: bool = True

    @property
    def symbol(self) -> str:
        symbols = {
            "agent": "A", "fire": "F", "coin": "C", "goblin": "G",
            "farmer": "N", "sheep": "S", "pumpkin": "P",
            "key": "K", "door": "D", "treasure": "T",
            "potion": "!", "sword": "/",
        }
        return symbols.get(self.kind, "?")

    def to_percept(self) -> str:
        """Generate a ground literal for the percept."""
        return f"at({self.kind},{self.x},{self.y})"


# ---------------------------------------------------------------------------
# Quest definition
# ---------------------------------------------------------------------------


@dataclass
class Quest:
    """A single quest in the curriculum."""

    quest_id: str
    name: str
    goal: str
    difficulty: int  # 1-5 (Easy → Very Hard)
    description: str = ""
    max_steps: int = 50

    # Win condition
    win_condition: str = "treasure"  # what entity must be reached

    # Map dimensions
    width: int = 10
    height: int = 10

    # Entity placement
    entities: List[Dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pre-defined quest curriculum
# ---------------------------------------------------------------------------


def build_quest_curriculum() -> List[Quest]:
    """Build the Retro Quest curriculum for compositional generalization testing.

    Quest levels and what they test:
      1  (Easy):       Navigate to coin, no hazards
      2  (Easy):       Navigate to coin, avoid fire (foundational knowledge needed)
      3  (Medium):     Collect key → open door → reach treasure
      4  (Hard):       Kill goblin → collect coin, fire present
      5  (Very Hard):  Use potion on fire → collect coin behind fire
    """
    quests = [
        Quest(
            quest_id="q1",
            name="The First Coin",
            goal="Retrieve the shiny coin!",
            difficulty=1,
            win_condition="coin",
            width=5,
            height=5,
            entities=[
                {"kind": "agent", "x": 0, "y": 2},
                {"kind": "coin", "x": 4, "y": 2},
            ],
        ),
        Quest(
            quest_id="q2",
            name="Fire and Coin",
            goal="Retrieve the shiny coin next to the fire!",
            difficulty=2,
            win_condition="coin",
            width=5,
            height=5,
            entities=[
                {"kind": "agent", "x": 0, "y": 2},
                {"kind": "coin", "x": 3, "y": 2},
                {"kind": "fire", "x": 3, "y": 1,
                 "properties": {"damage": 10, "harmful": True}},
            ],
        ),
        Quest(
            quest_id="q3",
            name="Key and Door",
            goal="Find the key, open the door, reach the treasure!",
            difficulty=3,
            win_condition="treasure",
            width=7,
            height=7,
            entities=[
                {"kind": "agent", "x": 0, "y": 3},
                {"kind": "key", "x": 2, "y": 3},
                {"kind": "door", "x": 3, "y": 3,
                 "properties": {"locked": True}},
                {"kind": "treasure", "x": 6, "y": 3},
            ],
        ),
        Quest(
            quest_id="q4",
            name="Goblin Guard",
            goal="Defeat the goblin guarding the coin! The fire is at the far side.",
            difficulty=4,
            win_condition="coin",
            width=6,
            height=6,
            entities=[
                {"kind": "agent", "x": 0, "y": 2},
                {"kind": "goblin", "x": 2, "y": 2,
                 "properties": {"hp": 2, "damage": 5}},
                {"kind": "coin", "x": 3, "y": 2},
                {"kind": "fire", "x": 5, "y": 5,
                 "properties": {"damage": 10, "harmful": True}},
            ],
        ),
        Quest(
            quest_id="q5",
            name="The Potion Solution",
            goal="Use the potion to extinguish the fire, then collect the coin!",
            difficulty=5,
            win_condition="coin",
            width=7,
            height=7,
            entities=[
                {"kind": "agent", "x": 0, "y": 3},
                {"kind": "potion", "x": 1, "y": 3,
                 "properties": {"effect": "extinguish"}},
                {"kind": "fire", "x": 3, "y": 3,
                 "properties": {"damage": 10, "harmful": True}},
                {"kind": "coin", "x": 5, "y": 3},
                {"kind": "goblin", "x": 6, "y": 0,
                 "properties": {"hp": 1, "damage": 3}},
            ],
        ),
    ]
    return quests


# ---------------------------------------------------------------------------
# The environment
# ---------------------------------------------------------------------------


class RetroQuestEnv:
    """2D grid-based RPG simulation environment.

    Provides the environment interface for AGEL-Comp:
      - Observation: grid state + structured entity list
      - Actions: move, attack, pickup, use, talk
      - Feedback: HP changes, item acquisition, quest completion
    """

    def __init__(self, quest: Quest, random_seed: Optional[int] = None) -> None:
        self.quest = quest
        self.width = quest.width
        self.height = quest.height
        self.entities: List[Entity] = []
        self.agent: Optional[Entity] = None
        self.agent_hp: int = 100
        self.agent_inventory: List[str] = []
        self.step_count: int = 0
        self.done: bool = False
        self.success: bool = False
        self._log: List[str] = []
        self._rng = random.Random(random_seed)

        self._init_world()

    def _init_world(self) -> None:
        """Initialize the world from the quest definition."""
        for ent_dict in self.quest.entities:
            entity = Entity(
                kind=ent_dict["kind"],
                x=ent_dict["x"],
                y=ent_dict["y"],
                properties=ent_dict.get("properties", {}),
            )
            self.entities.append(entity)
            if entity.kind == "agent":
                self.agent = entity

        if self.agent is None:
            raise ValueError("Quest must have an 'agent' entity")

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def get_state(self) -> Dict[str, Any]:
        """Return the current environment state S_t."""
        entities_list: List[Dict] = []
        for ent in self.entities:
            if ent.alive:
                d = {
                    "kind": ent.kind,
                    "x": ent.x, "y": ent.y,
                }
                if ent.properties:
                    d["props"] = ent.properties
                entities_list.append(d)

        return {
            "agent_x": self.agent.x if self.agent else -1,
            "agent_y": self.agent.y if self.agent else -1,
            "agent_hp": self.agent_hp,
            "inventory": list(self.agent_inventory),
            "entities": entities_list,
            "grid_size": [self.width, self.height],
            "step": self.step_count,
        }

    def get_percept(self) -> List[str]:
        """Return structured percept P_t as ground literals."""
        state = self.get_state()
        literals: List[str] = []

        # Agent state
        literals.append(f"at(agent,{state['agent_x']},{state['agent_y']})")
        literals.append(f"hp({state['agent_hp']})")

        # Entities
        for ent in state["entities"]:
            if ent["kind"] == "agent":
                continue
            literals.append(f"at({ent['kind']},{ent['x']},{ent['y']})")
            for key, val in ent.get("props", {}).items():
                if isinstance(val, bool) and val:
                    literals.append(f"is_{key}({ent['kind']})")

        # Inventory
        for item in state["inventory"]:
            literals.append(f"has({item})")

        return sorted(literals)

    def get_available_actions(self) -> List[str]:
        """Return actions currently available to the agent."""
        actions: List[str] = [
            "move(up)", "move(down)", "move(left)", "move(right)",
            "stay()",
        ]

        # Check adjacent entities for interaction actions
        adj = self._get_adjacent_entities()
        for ent in adj:
            if ent.kind == "coin":
                actions.append("pickup(coin)")
            elif ent.kind == "key":
                actions.append("pickup(key)")
            elif ent.kind == "potion":
                actions.append("pickup(potion)")
            elif ent.kind == "sword":
                actions.append("pickup(sword)")
            elif ent.kind == "treasure":
                actions.append("pickup(treasure)")
            elif ent.kind == "door" and ent.properties.get("locked"):
                actions.append("use_key(door)")
            elif ent.kind == "goblin":
                actions.append("attack(goblin)")
            elif ent.kind == "fire" and "potion" in self.agent_inventory:
                actions.append("use_potion(fire)")

        return actions

    def _get_adjacent_entities(self) -> List[Entity]:
        """Get entities adjacent to the agent (Manhattan distance 1)."""
        if self.agent is None:
            return []
        adj: List[Entity] = []
        for ent in self.entities:
            if not ent.alive or ent.kind == "agent":
                continue
            dist = abs(ent.x - self.agent.x) + abs(ent.y - self.agent.y)
            if dist == 1:
                adj.append(ent)
        return adj

    # ------------------------------------------------------------------
    # Action execution
    # ------------------------------------------------------------------

    def execute(self, action: str) -> str:
        """Execute an action and return feedback F_t."""
        self.step_count += 1
        feedback = ""

        # Parse action
        if action.startswith("move("):
            direction = action[5:-1]
            feedback = self._do_move(direction)
        elif action.startswith("pickup("):
            item = action[7:-1]
            feedback = self._do_pickup(item)
        elif action.startswith("attack("):
            target = action[7:-1]
            feedback = self._do_attack(target)
        elif action.startswith("use_key("):
            target = action[8:-1]
            feedback = self._do_use_key(target)
        elif action.startswith("use_potion("):
            target = action[11:-1]
            feedback = self._do_use_potion(target)
        elif action == "stay()":
            feedback = "HP: 0"
        else:
            feedback = f"Unknown action: {action}"

        # Check step limit
        if self.step_count >= self.quest.max_steps:
            self.done = True
            feedback += " | Game Over: step limit"

        # Check win condition
        if self._check_win():
            self.done = True
            self.success = True
            feedback += f" | Quest Complete: {self.quest.goal}"

        self._log.append(f"[{self.step_count}] {action} → {feedback}")
        return feedback

    def _do_move(self, direction: str) -> str:
        """Move agent in a direction."""
        if self.agent is None:
            return "HP: 0"

        dx, dy = 0, 0
        if direction == "up":
            dy = -1
        elif direction == "down":
            dy = 1
        elif direction == "left":
            dx = -1
        elif direction == "right":
            dx = 1

        new_x = self.agent.x + dx
        new_y = self.agent.y + dy

        # Boundary check
        if not (0 <= new_x < self.width and 0 <= new_y < self.height):
            return "HP: 0 | blocked: wall"

        # Check for entity at new position
        blocking_entity = self._entity_at(new_x, new_y)
        if blocking_entity and blocking_entity.alive:
            # Fire: take damage
            if blocking_entity.kind == "fire" and blocking_entity.properties.get("harmful"):
                dmg = blocking_entity.properties.get("damage", 10)
                self.agent_hp -= dmg
                if self.agent_hp <= 0:
                    self.done = True
                    return f"HP: -{dmg} | Game Over: died in fire"
                return f"HP: -{dmg} | damaged by fire"

            # Goblin: blocked (must attack first)
            if blocking_entity.kind == "goblin":
                return "HP: 0 | blocked: goblin"

            # Door: blocked (must unlock first)
            if blocking_entity.kind == "door" and blocking_entity.properties.get("locked"):
                return "HP: 0 | blocked: locked door"

        # Move
        self.agent.x = new_x
        self.agent.y = new_y
        return "HP: 0"

    def _do_pickup(self, item: str) -> str:
        """Pick up an adjacent item."""
        if self.agent is None:
            return "HP: 0"

        adj = self._get_adjacent_entities()
        for ent in adj:
            if ent.kind == item and ent.alive:
                if item == "treasure":
                    # Don't add to inventory, quest completion
                    self.done = True
                    self.success = True
                    self.agent_inventory.append(item)
                    return f"HP: 0 | Picked up {item}"
                self.agent_inventory.append(item)
                ent.alive = False
                return f"HP: 0 | Picked up {item}"

        return "HP: 0 | Nothing to pickup"

    def _do_attack(self, target: str) -> str:
        """Attack an adjacent entity."""
        if self.agent is None:
            return "HP: 0"

        adj = self._get_adjacent_entities()
        for ent in adj:
            if ent.kind == target and ent.alive:
                ent.properties["hp"] = ent.properties.get("hp", 1) - 1
                if ent.properties["hp"] <= 0:
                    ent.alive = False
                    return f"HP: 0 | Defeated {target}"
                # Goblin counterattacks
                if ent.kind == "goblin" and ent.alive:
                    dmg = ent.properties.get("damage", 5)
                    self.agent_hp -= dmg
                    if self.agent_hp <= 0:
                        self.done = True
                        return f"HP: -{dmg} | Game Over: slain by goblin"
                    return f"HP: -{dmg} | Hit goblin, goblin counterattacks"

        return "HP: 0 | No target"

    def _do_use_key(self, target: str) -> str:
        """Use a key on an adjacent door."""
        if "key" not in self.agent_inventory:
            return "HP: 0 | No key"

        adj = self._get_adjacent_entities()
        for ent in adj:
            if ent.kind == "door" and ent.properties.get("locked"):
                ent.properties["locked"] = False
                self.agent_inventory.remove("key")
                return "HP: 0 | Door unlocked"

        return "HP: 0 | No locked door nearby"

    def _do_use_potion(self, target: str) -> str:
        """Use a potion on an adjacent entity."""
        if "potion" not in self.agent_inventory:
            return "HP: 0 | No potion"

        adj = self._get_adjacent_entities()
        for ent in adj:
            if ent.kind == target and ent.alive:
                if ent.kind == "fire":
                    ent.alive = False
                    ent.properties["harmful"] = False
                    self.agent_inventory.remove("potion")
                    return "HP: 0 | Fire extinguished"

        return "HP: 0 | No valid target for potion"

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def _entity_at(self, x: int, y: int) -> Optional[Entity]:
        """Get entity at a grid position."""
        for ent in self.entities:
            if ent.alive and ent.x == x and ent.y == y:
                return ent
        return None

    def _check_win(self) -> bool:
        """Check if the win condition is met."""
        target = self.quest.win_condition
        if target in self.agent_inventory:
            return True
        # Check if target entity is dead/collected
        for ent in self.entities:
            if ent.kind == target and not ent.alive:
                return True
        return False

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self) -> str:
        """Render the grid as ASCII."""
        grid = [["." for _ in range(self.width)] for _ in range(self.height)]
        for ent in self.entities:
            if ent.alive:
                grid[ent.y][ent.x] = ent.symbol

        lines = [f"  {self.quest.name}  (step {self.step_count})"]
        lines.append(f"  HP: {self.agent_hp}  Inv: {self.agent_inventory}")
        lines.append("  " + "-" * (self.width * 2))
        for row in grid:
            lines.append("  " + " ".join(row))
        lines.append("  " + "-" * (self.width * 2))
        return "\n".join(lines)

    def get_log(self) -> List[str]:
        return list(self._log)

    # ------------------------------------------------------------------
    # Test runner
    # ------------------------------------------------------------------

    @staticmethod
    def run_all_quests(
        agent: "AGELAgent",  # type: ignore[name-defined]
        quests: Optional[List[Quest]] = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Run the full quest curriculum and return results."""
        from agel_comp.agent import AGELAgent  # noqa: F811

        if quests is None:
            quests = build_quest_curriculum()

        results: Dict[str, bool] = {}

        for quest in quests:
            env = RetroQuestEnv(quest)

            # Generate the trajectory
            states_and_actions: List[Tuple[Dict, List[str]]] = []
            for _ in range(quest.max_steps):
                state = env.get_state()
                actions = env.get_available_actions()
                states_and_actions.append((state, actions))

            def feedback_fn(action: str, state: Dict) -> str:
                return env.execute(action)

            success = agent.run_quest(
                quest_id=quest.quest_id,
                goal=quest.goal,
                states_and_actions=states_and_actions,
                feedback_fn=feedback_fn,
                expected_outcome="Quest Complete",
            )
            results[quest.quest_id] = success

            if verbose:
                print(f"  {quest.quest_id} ({quest.name}): "
                      f"{'PASS' if success else 'FAIL'}")

        return results
