"""
CRDT — Conflict-free Replicated Data Types for distributed state.

In a decentralized system, multiple Peers may update shared state concurrently.
CRDTs guarantee eventual consistency without coordination:
  - Every Peer can write locally
  - Merges are commutative, associative, and idempotent
  - No locks, no consensus protocol needed

Implemented types:
  - GCounter: monotonically increasing counter (e.g., global token usage)
  - LWWRegister: last-writer-wins register (e.g., artifact status)
  - ORSet: observed-remove set (e.g., peer membership)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

T = TypeVar("T")


# ---------------------------------------------------------------------------
# G-Counter (Grow-only Counter)
# ---------------------------------------------------------------------------

@dataclass
class GCounter:
    """
    A grow-only counter where each node has its own monotonic counter.

    The global value is the sum of all node counters.
    Merge = element-wise max.

    Usage: tracking global token consumption across all Peers.
    """

    counts: dict[str, int] = field(default_factory=dict)

    def increment(self, node_id: str, amount: int = 1) -> None:
        """Increment this node's counter."""
        self.counts[node_id] = self.counts.get(node_id, 0) + amount

    @property
    def value(self) -> int:
        """Global counter value = sum of all node counters."""
        return sum(self.counts.values())

    def merge(self, other: GCounter) -> GCounter:
        """Merge two G-Counters (element-wise max)."""
        all_keys = set(self.counts) | set(other.counts)
        return GCounter(
            counts={
                k: max(self.counts.get(k, 0), other.counts.get(k, 0))
                for k in all_keys
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {"counts": dict(self.counts)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GCounter:
        return cls(counts=data.get("counts", {}))


# ---------------------------------------------------------------------------
# LWW-Register (Last-Writer-Wins Register)
# ---------------------------------------------------------------------------

@dataclass
class LWWRegister(Generic[T]):
    """
    A register where the most recent write wins (by wall-clock timestamp).

    Each write records (value, timestamp). Merge picks the newer timestamp.

    Usage: artifact status, claimed_by fields.
    """

    value: T | None = None
    timestamp: float = 0.0  # Unix timestamp (time.time())

    def set(self, value: T, ts: float | None = None) -> None:
        """Set the register value. Only succeeds if ts > current timestamp."""
        ts = ts or time.time()
        if ts > self.timestamp:
            self.value = value
            self.timestamp = ts

    def merge(self, other: LWWRegister[T]) -> LWWRegister[T]:
        """Merge: the register with the higher timestamp wins."""
        if other.timestamp > self.timestamp:
            return LWWRegister(value=other.value, timestamp=other.timestamp)
        return LWWRegister(value=self.value, timestamp=self.timestamp)

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "timestamp": self.timestamp}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LWWRegister:
        return cls(value=data.get("value"), timestamp=data.get("timestamp", 0.0))


# ---------------------------------------------------------------------------
# OR-Set (Observed-Remove Set)
# ---------------------------------------------------------------------------

@dataclass
class ORSet(Generic[T]):
    """
    A set that supports both add and remove without conflicts.

    Each element is tagged with a unique add-token. Remove deletes specific
    tokens, so concurrent add + remove of the same element resolves to "added"
    (add wins over remove of different tokens).

    Usage: peer membership set — Peers can join and leave freely.
    """

    # element → set of unique tags (each add creates a new tag)
    _elements: dict[str, set[str]] = field(default_factory=dict)
    # All tags that have been removed
    _tombstones: set[str] = field(default_factory=set)
    _counter: int = 0

    def _make_tag(self, node_id: str) -> str:
        self._counter += 1
        return f"{node_id}:{self._counter}:{time.time()}"

    def add(self, element: str, node_id: str = "local") -> None:
        """Add an element with a unique tag."""
        tag = self._make_tag(node_id)
        if element not in self._elements:
            self._elements[element] = set()
        self._elements[element].add(tag)

    def remove(self, element: str) -> None:
        """Remove an element by tombstoning all its current tags."""
        if element in self._elements:
            self._tombstones |= self._elements[element]
            del self._elements[element]

    @property
    def elements(self) -> set[str]:
        """Current set of live elements."""
        result = set()
        for elem, tags in self._elements.items():
            live_tags = tags - self._tombstones
            if live_tags:
                result.add(elem)
        return result

    def __contains__(self, element: str) -> bool:
        if element not in self._elements:
            return False
        return bool(self._elements[element] - self._tombstones)

    def __len__(self) -> int:
        return len(self.elements)

    def merge(self, other: ORSet[T]) -> ORSet[T]:
        """Merge two OR-Sets."""
        merged = ORSet()
        # Union of all elements and their tags
        all_elements = set(self._elements) | set(other._elements)
        for elem in all_elements:
            tags_self = self._elements.get(elem, set())
            tags_other = other._elements.get(elem, set())
            merged._elements[elem] = tags_self | tags_other
        # Union of tombstones
        merged._tombstones = self._tombstones | other._tombstones
        merged._counter = max(self._counter, other._counter)
        return merged

    def to_dict(self) -> dict[str, Any]:
        return {
            "elements": {k: list(v) for k, v in self._elements.items()},
            "tombstones": list(self._tombstones),
            "counter": self._counter,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ORSet:
        s = cls()
        s._elements = {k: set(v) for k, v in data.get("elements", {}).items()}
        s._tombstones = set(data.get("tombstones", []))
        s._counter = data.get("counter", 0)
        return s
