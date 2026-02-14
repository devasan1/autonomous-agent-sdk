"""
Artifact — the fundamental unit of information in the decentralized Space.

Everything that flows between Peers is an Artifact: tasks to be done, results
produced, execution traces, learned strategies, and distilled principles.

The Artifact type hierarchy forms a knowledge pyramid:
    Principle  (few, high-abstraction, high-confidence)
    Strategy   (medium, reusable patterns)
    Trace      (many, raw execution records)
    Result     (task outputs)
    Task       (work requests)
    Signal     (ephemeral system events)
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from nexus.types import AgentCapability, ContentPart, TaskConstraints, TokenUsage, new_id


# ---------------------------------------------------------------------------
# Artifact types
# ---------------------------------------------------------------------------

class ArtifactType(StrEnum):
    """Categories of shared work objects in the Space."""

    TASK = "task"            # Work request — "I need this done"
    RESULT = "result"        # Task output — "Here's what I produced"
    TRACE = "trace"          # Execution record — "Here's how I did it"
    STRATEGY = "strategy"    # Reusable pattern — "This approach works for X"
    PRINCIPLE = "principle"  # Distilled knowledge — "The rule is ..."
    SIGNAL = "signal"        # Ephemeral system event (heartbeat, reputation update)


class ArtifactStatus(StrEnum):
    """Lifecycle states for artifacts (mainly Tasks)."""

    OPEN = "open"            # Available for claiming
    CLAIMED = "claimed"      # A Peer has taken ownership
    WORKING = "working"      # Actively being processed
    DONE = "done"            # Successfully completed
    FAILED = "failed"        # Failed (may be retried)
    EXPIRED = "expired"      # TTL exceeded


# ---------------------------------------------------------------------------
# Artifact
# ---------------------------------------------------------------------------

class Artifact(BaseModel):
    """
    An immutable-ish unit of information shared through Space.

    Artifacts are the sole medium of interaction between Peers. A Peer never
    directly calls another Peer — it publishes and consumes Artifacts.

    Artifacts are versioned (for CRDT LWW conflict resolution) and content-
    addressed (hash for deduplication).
    """

    id: str = Field(default_factory=new_id)
    type: ArtifactType
    status: ArtifactStatus = ArtifactStatus.OPEN

    # Provenance
    created_by: str = ""            # peer_id of creator
    created_at: datetime = Field(default_factory=datetime.utcnow)
    claimed_by: str | None = None   # peer_id that claimed this
    claimed_at: datetime | None = None

    # Content — flexible key-value payload
    content: dict[str, Any] = Field(default_factory=dict)
    parts: list[ContentPart] = Field(default_factory=list)

    # Relationships
    parent_id: str | None = None    # The artifact this responds to (result→task)
    dependencies: list[str] = Field(default_factory=list)  # Must be DONE before this
    tags: list[str] = Field(default_factory=list)

    # Constraints (for TASK artifacts)
    constraints: TaskConstraints = Field(default_factory=TaskConstraints)
    required_capabilities: AgentCapability | None = None

    # Lifecycle
    version: int = 1               # Incremented on update (LWW clock)
    ttl_seconds: float | None = None
    max_retries: int = 3
    retry_count: int = 0

    # Metrics (populated after execution)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    quality_score: float | None = None
    latency_seconds: float | None = None

    # Metadata
    metadata: dict[str, Any] = Field(default_factory=dict)

    # --- Computed ---

    @property
    def content_hash(self) -> str:
        """Deterministic hash of content for deduplication."""
        raw = json.dumps(self.content, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    @property
    def is_terminal(self) -> bool:
        return self.status in (ArtifactStatus.DONE, ArtifactStatus.FAILED, ArtifactStatus.EXPIRED)

    @property
    def is_expired(self) -> bool:
        if self.ttl_seconds is None:
            return False
        elapsed = (datetime.utcnow() - self.created_at).total_seconds()
        return elapsed > self.ttl_seconds

    @property
    def can_retry(self) -> bool:
        return self.retry_count < self.max_retries

    # --- Lifecycle mutations ---

    def claim(self, peer_id: str) -> bool:
        """Attempt to claim this artifact. Returns False if already claimed."""
        if self.status != ArtifactStatus.OPEN:
            return False
        self.status = ArtifactStatus.CLAIMED
        self.claimed_by = peer_id
        self.claimed_at = datetime.utcnow()
        self.version += 1
        return True

    def start_work(self) -> None:
        self.status = ArtifactStatus.WORKING
        self.version += 1

    def complete(self, quality_score: float | None = None) -> None:
        self.status = ArtifactStatus.DONE
        self.quality_score = quality_score
        self.version += 1

    def fail(self, error: str) -> None:
        self.status = ArtifactStatus.FAILED
        self.metadata["error"] = error
        self.version += 1

    def reset_for_retry(self) -> None:
        if self.status == ArtifactStatus.FAILED and self.can_retry:
            self.status = ArtifactStatus.OPEN
            self.claimed_by = None
            self.claimed_at = None
            self.retry_count += 1
            self.version += 1


# ---------------------------------------------------------------------------
# Convenience constructors
# ---------------------------------------------------------------------------

def task_artifact(
    description: str,
    *,
    created_by: str = "",
    dependencies: list[str] | None = None,
    tags: list[str] | None = None,
    constraints: TaskConstraints | None = None,
    required_capabilities: AgentCapability | None = None,
    input_data: dict[str, Any] | None = None,
    **metadata: Any,
) -> Artifact:
    """Create a TASK artifact."""
    content: dict[str, Any] = {"description": description}
    if input_data:
        content["input_data"] = input_data
    return Artifact(
        type=ArtifactType.TASK,
        created_by=created_by,
        content=content,
        dependencies=dependencies or [],
        tags=tags or [],
        constraints=constraints or TaskConstraints(),
        required_capabilities=required_capabilities,
        metadata=metadata,
    )


def result_artifact(
    parent_id: str,
    content_text: str,
    *,
    created_by: str = "",
    quality_score: float | None = None,
    data: dict[str, Any] | None = None,
    token_usage: TokenUsage | None = None,
) -> Artifact:
    """Create a RESULT artifact linked to a parent TASK."""
    content: dict[str, Any] = {"text": content_text}
    if data:
        content["data"] = data
    return Artifact(
        type=ArtifactType.RESULT,
        status=ArtifactStatus.DONE,
        created_by=created_by,
        parent_id=parent_id,
        content=content,
        quality_score=quality_score,
        token_usage=token_usage or TokenUsage(),
    )


def trace_artifact(
    parent_id: str,
    *,
    created_by: str = "",
    task_pattern: str = "",
    strategy: list[str] | None = None,
    tools_used: list[str] | None = None,
    quality_score: float = 0.0,
    token_usage: TokenUsage | None = None,
    latency_seconds: float = 0.0,
    context: dict[str, Any] | None = None,
) -> Artifact:
    """Create a TRACE artifact recording execution experience."""
    return Artifact(
        type=ArtifactType.TRACE,
        status=ArtifactStatus.DONE,
        created_by=created_by,
        parent_id=parent_id,
        content={
            "task_pattern": task_pattern,
            "strategy": strategy or [],
            "tools_used": tools_used or [],
            "context": context or {},
        },
        quality_score=quality_score,
        token_usage=token_usage or TokenUsage(),
        latency_seconds=latency_seconds,
    )


def strategy_artifact(
    domain: str,
    steps: list[str],
    *,
    created_by: str = "",
    evidence_count: int = 0,
    confidence: float = 0.0,
    source_traces: list[str] | None = None,
) -> Artifact:
    """Create a STRATEGY artifact — a reusable approach pattern."""
    return Artifact(
        type=ArtifactType.STRATEGY,
        status=ArtifactStatus.DONE,
        created_by=created_by,
        content={
            "domain": domain,
            "steps": steps,
            "evidence_count": evidence_count,
            "source_traces": source_traces or [],
        },
        quality_score=confidence,
        tags=[domain],
    )


def principle_artifact(
    domain: str,
    principle: str,
    *,
    created_by: str = "",
    evidence_count: int = 0,
    confidence: float = 0.0,
    source_strategies: list[str] | None = None,
) -> Artifact:
    """Create a PRINCIPLE artifact — high-level distilled knowledge."""
    return Artifact(
        type=ArtifactType.PRINCIPLE,
        status=ArtifactStatus.DONE,
        created_by=created_by,
        content={
            "domain": domain,
            "principle": principle,
            "evidence_count": evidence_count,
            "source_strategies": source_strategies or [],
        },
        quality_score=confidence,
        tags=[domain],
    )
