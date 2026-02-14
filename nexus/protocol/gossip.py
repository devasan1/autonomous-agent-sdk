"""
Gossip Protocol — decentralized peer discovery and health monitoring.

No registration center. Peers discover each other through epidemic-style
information spreading:

1. Each Peer periodically picks 2-3 random known peers
2. Exchanges its local view (who it knows, their capabilities, health)
3. Merges the received view into its own (CRDT OR-Set for membership)

Properties:
  - New peer joins by knowing ANY one existing peer (seed)
  - Dead peers are automatically expired from views
  - Capability vectors propagate network-wide in O(log N) gossip rounds
  - No single point of failure

Transport: multiprocessing shared memory + Unix domain socket for
single-machine deployments.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any

from nexus.protocol.crdt import ORSet
from nexus.types import AgentCapability

logger = logging.getLogger("nexus.gossip")


# ---------------------------------------------------------------------------
# Peer Info (what we gossip about)
# ---------------------------------------------------------------------------

@dataclass
class PeerInfo:
    """Information about a peer, exchanged during gossip rounds."""

    peer_id: str
    name: str
    capabilities: AgentCapability
    load: int = 0              # Number of tasks currently working on
    last_seen: float = 0.0     # Unix timestamp of last heartbeat
    health: str = "alive"      # alive | suspect | dead
    endpoint: str = ""         # For future distributed use
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_alive(self) -> bool:
        return self.health == "alive"

    @property
    def is_stale(self) -> bool:
        """Peer hasn't been seen in 30 seconds."""
        return time.time() - self.last_seen > 30.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "peer_id": self.peer_id,
            "name": self.name,
            "capabilities": self.capabilities.model_dump(),
            "load": self.load,
            "last_seen": self.last_seen,
            "health": self.health,
            "endpoint": self.endpoint,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PeerInfo:
        return cls(
            peer_id=data["peer_id"],
            name=data["name"],
            capabilities=AgentCapability(**data.get("capabilities", {})),
            load=data.get("load", 0),
            last_seen=data.get("last_seen", 0.0),
            health=data.get("health", "alive"),
            endpoint=data.get("endpoint", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Gossip View (local knowledge of the network)
# ---------------------------------------------------------------------------

class GossipView:
    """
    A Peer's local view of the entire cluster.

    Maintained via gossip exchanges — eventually converges to the true state
    of the cluster across all Peers.
    """

    def __init__(self) -> None:
        self.peers: dict[str, PeerInfo] = {}
        self.membership: ORSet = ORSet()  # CRDT for add/remove tracking
        self._version: int = 0

    def update_self(self, info: PeerInfo) -> None:
        """Update this peer's own entry (heartbeat)."""
        info.last_seen = time.time()
        info.health = "alive"
        self.peers[info.peer_id] = info
        if info.peer_id not in self.membership:
            self.membership.add(info.peer_id, info.peer_id)
        self._version += 1

    def merge(self, other_peers: dict[str, PeerInfo]) -> int:
        """
        Merge another peer's view into ours.

        Returns number of new/updated entries.
        """
        changes = 0
        for pid, info in other_peers.items():
            existing = self.peers.get(pid)
            if not existing or info.last_seen > existing.last_seen:
                self.peers[pid] = info
                if pid not in self.membership:
                    self.membership.add(pid, pid)
                changes += 1
        self._version += 1
        return changes

    def expire_stale(self, timeout: float = 30.0) -> list[str]:
        """Mark stale peers as suspect/dead. Returns list of expired peer IDs."""
        now = time.time()
        expired = []
        for pid, info in list(self.peers.items()):
            age = now - info.last_seen
            if age > timeout * 3:
                info.health = "dead"
                self.membership.remove(pid)
                expired.append(pid)
            elif age > timeout:
                info.health = "suspect"
        return expired

    @property
    def alive_peers(self) -> list[PeerInfo]:
        """Get all currently alive peers."""
        return [p for p in self.peers.values() if p.is_alive]

    @property
    def peer_count(self) -> int:
        return len(self.membership)

    def random_peers(self, k: int = 3, exclude: str | None = None) -> list[PeerInfo]:
        """Pick k random alive peers (excluding self)."""
        candidates = [p for p in self.alive_peers if p.peer_id != exclude]
        return random.sample(candidates, min(k, len(candidates)))

    def find_capable(
        self,
        required: AgentCapability,
        top_k: int = 5,
        exclude: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Find peers whose capabilities best match the requirement."""
        exclude = exclude or set()
        scored = []
        for info in self.alive_peers:
            if info.peer_id in exclude:
                continue
            sim = info.capabilities.cosine_similarity(required)
            scored.append((info.peer_id, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def to_dict(self) -> dict[str, Any]:
        return {pid: info.to_dict() for pid, info in self.peers.items()}


# ---------------------------------------------------------------------------
# Gossip Agent (runs as an async task inside each Peer)
# ---------------------------------------------------------------------------

class GossipAgent:
    """
    Manages gossip protocol for a single Peer.

    In single-machine mode, gossip exchanges happen through the shared Space
    (via SIGNAL artifacts). In distributed mode, this would use UDP/TCP.
    """

    def __init__(
        self,
        peer_info: PeerInfo,
        interval: float = 2.0,      # Gossip every N seconds
        fanout: int = 3,             # Number of peers to gossip with each round
        expire_timeout: float = 30.0,
    ) -> None:
        self.my_info = peer_info
        self.view = GossipView()
        self.interval = interval
        self.fanout = fanout
        self.expire_timeout = expire_timeout
        self.alive = False

        # Register self
        self.view.update_self(self.my_info)

    async def run(self, space: Any) -> None:
        """
        Run the gossip loop.

        In single-machine mode, we use the Space to exchange views
        by publishing SIGNAL artifacts.
        """
        from nexus.core.artifact import Artifact, ArtifactType, ArtifactStatus
        from nexus.core.space import ArtifactFilter

        self.alive = True
        logger.info(f"📡 Gossip started for [{self.my_info.name}]")

        try:
            while self.alive:
                # 1. Heartbeat: update our own info
                self.my_info.last_seen = time.time()
                self.view.update_self(self.my_info)

                # 2. Publish our view as a SIGNAL artifact
                signal = Artifact(
                    type=ArtifactType.SIGNAL,
                    status=ArtifactStatus.DONE,
                    created_by=self.my_info.peer_id,
                    content={
                        "gossip_type": "view_exchange",
                        "peers": self.view.to_dict(),
                    },
                    ttl_seconds=self.interval * 5,  # Expire quickly
                    tags=["gossip"],
                )
                await space.publish(signal)

                # 3. Read other peers' gossip signals
                others = await space.scan(ArtifactFilter(
                    types=[ArtifactType.SIGNAL],
                    tags=["gossip"],
                    limit=20,
                ))
                for sig in others:
                    if sig.created_by == self.my_info.peer_id:
                        continue
                    other_peers_data = sig.content.get("peers", {})
                    other_peers = {
                        pid: PeerInfo.from_dict(pdata)
                        for pid, pdata in other_peers_data.items()
                    }
                    self.view.merge(other_peers)

                # 4. Expire stale peers
                expired = self.view.expire_stale(self.expire_timeout)
                if expired:
                    logger.debug(f"[{self.my_info.name}] Expired peers: {expired}")

                await asyncio.sleep(self.interval)
        finally:
            self.alive = False

    def stop(self) -> None:
        self.alive = False
