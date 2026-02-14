"""
Nexus — A decentralized, self-organizing agent swarm framework.

Core design principles:
  1. Decentralized: no central orchestrator, Peers are autonomous
  2. Stigmergy: Peers interact through shared Space, not direct calls
  3. Emergent intelligence: collective behavior arises from simple rules
  4. Self-improving: the swarm gets smarter with every task (trace → strategy → principle)
  5. Resilient: any Peer can crash without affecting the swarm

Three primitives:
  - Peer: autonomous agent node with self-driven sense→decide→act loop
  - Artifact: shared work object (task, result, trace, strategy, principle)
  - Space: shared blackboard where Peers publish and consume Artifacts
"""

# --- New decentralized API (v2) ---
from nexus.core.peer import Peer, PeerTool, tool  # noqa: F401
from nexus.core.artifact import (  # noqa: F401
    Artifact,
    ArtifactType,
    ArtifactStatus,
    task_artifact,
    result_artifact,
    trace_artifact,
    strategy_artifact,
    principle_artifact,
)
from nexus.core.space import SQLiteSpace, ArtifactFilter  # noqa: F401
from nexus.runtime.supervisor import Swarm, swarm  # noqa: F401
from nexus.intelligence.eigentrust import EigenTrust  # noqa: F401
from nexus.intelligence.crystallizer import Crystallizer  # noqa: F401
from nexus.intelligence.evolution import StrategyEvolver  # noqa: F401
from nexus.protocol.gossip import GossipAgent, GossipView  # noqa: F401
from nexus.protocol.crdt import GCounter, LWWRegister, ORSet  # noqa: F401

# --- Shared types (reused from v1) ---
from nexus.core.message import Message, Role  # noqa: F401
from nexus.types import AgentCapability, AgentCapability as Capabilities  # noqa: F401
from nexus.types import TaskConstraints, TokenUsage  # noqa: F401

# --- Legacy API (v1, kept for backward compat) ---
from nexus.core.agent import Agent  # noqa: F401

__version__ = "2.0.0"

__all__ = [
    # === New Decentralized API ===
    # Core primitives
    "Peer",
    "PeerTool",
    "tool",
    "Artifact",
    "ArtifactType",
    "ArtifactStatus",
    "SQLiteSpace",
    "ArtifactFilter",
    # Swarm management
    "Swarm",
    "swarm",
    # Intelligence
    "EigenTrust",
    "Crystallizer",
    "StrategyEvolver",
    # Protocol
    "GossipAgent",
    "GossipView",
    "GCounter",
    "LWWRegister",
    "ORSet",
    # Artifact constructors
    "task_artifact",
    "result_artifact",
    "trace_artifact",
    "strategy_artifact",
    "principle_artifact",
    # === Shared types ===
    "Message",
    "Role",
    "AgentCapability",
    "Capabilities",
    "TaskConstraints",
    "TokenUsage",
    # === Legacy ===
    "Agent",
    # Version
    "__version__",
]
