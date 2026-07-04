"""
Episodic Memory — fixed-size buffer for recent experiences.

Each experience is an Episode: e = (S_t, A_t, F_t)
  S_t: state (set of ground literals)
  A_t: action plan (list of action descriptions)
  F_t: feedback signals (list of outcome descriptions)

Reference: Shahid & Rothe (2026), Section 3.5, Page 6.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional


@dataclass
class Episode:
    """A single experience: state, action, feedback tuple."""

    state: List[str]    # ground literals describing S_t
    actions: List[str]  # action descriptions in A_t
    feedback: List[str]  # feedback signals F_t (content + intensity)

    # Optional metadata
    quest_id: Optional[str] = None
    timestamp: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "state": self.state,
            "actions": self.actions,
            "feedback": self.feedback,
            "quest_id": self.quest_id,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "Episode":
        return cls(
            state=d["state"],
            actions=d["actions"],
            feedback=d["feedback"],
            quest_id=d.get("quest_id"),
            timestamp=d.get("timestamp", 0.0),
        )

    def state_set(self) -> frozenset:
        return frozenset(self.state)


class EpisodicMemory:
    """Fixed-size circular buffer of recent experiences."""

    def __init__(self, capacity: int = 1000) -> None:
        self._capacity = capacity
        self._buffer: Deque[Episode] = deque(maxlen=capacity)
        self._total_recorded: int = 0

    def record(self, episode: Episode) -> None:
        """Store a new episode."""
        self._buffer.append(episode)
        self._total_recorded += 1

    def record_episodes(self, episodes: List[Episode]) -> None:
        """Store multiple episodes at once."""
        for ep in episodes:
            self.record(ep)

    def get_recent(self, n: int = 10) -> List[Episode]:
        """Return the n most recent episodes."""
        items = list(self._buffer)
        return items[-n:] if n < len(items) else items

    def search(
        self,
        action: Optional[str] = None,
        feedback_contains: Optional[str] = None,
        state_contains: Optional[str] = None,
    ) -> List[Episode]:
        """Search episodes by action, feedback, or state content.

        Used by MCS to find "minimal pair" experiences.
        """
        results: List[Episode] = []
        for ep in self._buffer:
            if action is not None:
                if not any(action in a for a in ep.actions):
                    continue
            if feedback_contains is not None:
                if not any(feedback_contains in f for f in ep.feedback):
                    continue
            if state_contains is not None:
                if not any(state_contains in s for s in ep.state):
                    continue
            results.append(ep)
        return results

    @property
    def size(self) -> int:
        return len(self._buffer)

    @property
    def total_recorded(self) -> int:
        return self._total_recorded

    def to_list(self) -> List[Dict]:
        return [ep.to_dict() for ep in self._buffer]

    @classmethod
    def from_list(cls, items: List[Dict], capacity: int = 1000) -> "EpisodicMemory":
        mem = cls(capacity=capacity)
        for d in items:
            mem.record(Episode.from_dict(d))
        return mem

    def __len__(self) -> int:
        return len(self._buffer)
