"""
EigenTrust — decentralized reputation system for peer trust scoring.

Unlike centralized ELO (where one authority updates ratings), EigenTrust
lets each Peer maintain its own local trust assessments. Through gossip,
these local assessments converge to a global trust vector.

The algorithm (simplified):
1. Each Peer i rates Peer j based on observed quality: trust[i][j]
2. Normalize: c[i][j] = trust[i][j] / sum(trust[i])
3. Global trust = dominant eigenvector of matrix C (via power iteration)
4. Pre-trusted peers provide the initial trust seed

Reference: Kamvar, S.D., Schlosser, M.T., Garcia-Molina, H. (2003)
"The EigenTrust Algorithm for Reputation Management in P2P Networks"

In our case:
  - Peers rate each other by the quality of RESULT artifacts they produce
  - Trust scores influence task claiming priority
  - Higher-trust Peers' traces are weighted more in strategy selection
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("nexus.eigentrust")


@dataclass
class TrustRecord:
    """A single trust observation: Peer i's assessment of Peer j."""
    from_peer: str
    to_peer: str
    score: float          # 0.0 - 1.0 (quality of work observed)
    task_id: str = ""
    weight: float = 1.0   # How much this record counts


class EigenTrust:
    """
    Decentralized trust computation.

    Each Peer runs an instance of this. The trust matrix is built from
    local observations + gossip-received observations from other Peers.
    """

    def __init__(
        self,
        pre_trusted: list[str] | None = None,
        alpha: float = 0.1,       # Weight of pre-trusted peers in convergence
        max_iterations: int = 20,  # Power iteration steps
        epsilon: float = 1e-6,     # Convergence threshold
    ) -> None:
        self.pre_trusted = set(pre_trusted or [])
        self.alpha = alpha
        self.max_iterations = max_iterations
        self.epsilon = epsilon

        # Local trust matrix: trust[i][j] = accumulated positive score
        self._local_trust: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        # Count of interactions for averaging
        self._interaction_count: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        # Cached global trust vector
        self._global_trust: dict[str, float] = {}
        self._dirty = True  # Whether global trust needs recomputation

    def record(self, record: TrustRecord) -> None:
        """Record a trust observation."""
        self._local_trust[record.from_peer][record.to_peer] += record.score * record.weight
        self._interaction_count[record.from_peer][record.to_peer] += 1
        self._dirty = True

    def merge_records(self, records: list[TrustRecord]) -> None:
        """Merge trust records received via gossip."""
        for r in records:
            self.record(r)

    def get_local_trust(self, from_peer: str, to_peer: str) -> float:
        """Get Peer i's trust in Peer j (normalized)."""
        if from_peer not in self._local_trust:
            return 0.0
        row = self._local_trust[from_peer]
        total = sum(row.values())
        if total == 0:
            return 0.0
        return row.get(to_peer, 0.0) / total

    def compute_global_trust(self) -> dict[str, float]:
        """
        Compute global trust vector using power iteration.

        t(k+1) = (1 - alpha) * C^T * t(k) + alpha * p

        Where:
          C = normalized local trust matrix
          p = pre-trusted peer distribution
          alpha = weight of pre-trusted seeds
        """
        if not self._dirty and self._global_trust:
            return self._global_trust

        # Collect all known peers
        all_peers: set[str] = set()
        for i, row in self._local_trust.items():
            all_peers.add(i)
            all_peers.update(row.keys())

        if not all_peers:
            return {}

        peers = sorted(all_peers)
        n = len(peers)
        peer_idx = {p: i for i, p in enumerate(peers)}

        # Build normalized trust matrix C
        C: list[list[float]] = [[0.0] * n for _ in range(n)]
        for i_peer, row in self._local_trust.items():
            total = sum(row.values())
            if total == 0:
                continue
            i = peer_idx.get(i_peer)
            if i is None:
                continue
            for j_peer, val in row.items():
                j = peer_idx.get(j_peer)
                if j is not None:
                    C[i][j] = val / total

        # Pre-trusted distribution p
        p = [0.0] * n
        if self.pre_trusted:
            for pt in self.pre_trusted:
                if pt in peer_idx:
                    p[peer_idx[pt]] = 1.0 / len(self.pre_trusted)
        else:
            # Uniform distribution as fallback
            for i in range(n):
                p[i] = 1.0 / n

        # Power iteration
        t = [1.0 / n] * n  # Start uniform

        for _ in range(self.max_iterations):
            t_new = [0.0] * n

            # t_new = (1 - alpha) * C^T * t + alpha * p
            for j in range(n):
                ct_j = sum(C[i][j] * t[i] for i in range(n))
                t_new[j] = (1 - self.alpha) * ct_j + self.alpha * p[j]

            # Normalize
            total = sum(t_new)
            if total > 0:
                t_new = [x / total for x in t_new]

            # Check convergence
            diff = sum(abs(t_new[i] - t[i]) for i in range(n))
            t = t_new
            if diff < self.epsilon:
                break

        self._global_trust = {peers[i]: t[i] for i in range(n)}
        self._dirty = False
        return self._global_trust

    def get_trust(self, peer_id: str) -> float:
        """Get the global trust score for a peer (0.0 - 1.0)."""
        trust = self.compute_global_trust()
        return trust.get(peer_id, 0.0)

    def get_ranking(self) -> list[tuple[str, float]]:
        """Get all peers ranked by global trust score."""
        trust = self.compute_global_trust()
        return sorted(trust.items(), key=lambda x: x[1], reverse=True)

    def to_trust_records(self, from_peer: str) -> list[TrustRecord]:
        """Export this peer's local trust as records (for gossip exchange)."""
        records = []
        if from_peer in self._local_trust:
            for to_peer, score in self._local_trust[from_peer].items():
                count = self._interaction_count[from_peer].get(to_peer, 1)
                records.append(TrustRecord(
                    from_peer=from_peer,
                    to_peer=to_peer,
                    score=score / count if count > 0 else 0.0,  # Average
                    weight=min(count / 10.0, 1.0),  # More interactions → more weight
                ))
        return records
