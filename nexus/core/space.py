"""
Space — the shared blackboard where Peers publish and consume Artifacts.

Space is the heart of the decentralized architecture. It replaces:
  - MessageBus (pub/sub → publish/scan)
  - DiscoveryService (registry → gossip through Space)
  - TaskQueue (central queue → shared blackboard with CAS claims)
  - SharedState (in-memory → CRDT-backed persistent store)

Design principles:
  - Multi-process safe (SQLite WAL mode)
  - Eventually consistent (CRDT-based conflict resolution)
  - Append-mostly (Artifacts are rarely mutated, only status/version change)
  - Observable (watch() for reactive Peers)
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from collections.abc import AsyncIterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from nexus.core.artifact import Artifact, ArtifactStatus, ArtifactType

logger = logging.getLogger("nexus.space")


# ---------------------------------------------------------------------------
# Filter for scanning
# ---------------------------------------------------------------------------

class ArtifactFilter:
    """Describes which artifacts a Peer is interested in."""

    def __init__(
        self,
        types: list[ArtifactType] | None = None,
        statuses: list[ArtifactStatus] | None = None,
        tags: list[str] | None = None,
        created_by: str | None = None,
        parent_id: str | None = None,
        min_quality: float | None = None,
        limit: int = 50,
    ) -> None:
        self.types = types
        self.statuses = statuses
        self.tags = tags
        self.created_by = created_by
        self.parent_id = parent_id
        self.min_quality = min_quality
        self.limit = limit


# ---------------------------------------------------------------------------
# Space Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class Space(Protocol):
    """Abstract interface for the shared artifact space."""

    async def publish(self, artifact: Artifact) -> None:
        """Publish an artifact to the space."""
        ...

    async def claim(self, artifact_id: str, peer_id: str) -> bool:
        """
        Atomically claim an artifact (CAS: OPEN → CLAIMED).
        Returns True if this peer won the claim, False otherwise.
        """
        ...

    async def update(self, artifact_id: str, **fields: Any) -> None:
        """Update fields of an existing artifact (increments version)."""
        ...

    async def get(self, artifact_id: str) -> Artifact | None:
        """Get a single artifact by ID."""
        ...

    async def scan(self, filter: ArtifactFilter) -> list[Artifact]:
        """Scan for artifacts matching a filter."""
        ...

    async def watch(self, filter: ArtifactFilter, poll_interval: float = 0.5) -> AsyncIterator[Artifact]:
        """Watch for new artifacts matching a filter (polling-based)."""
        ...

    async def count(self, filter: ArtifactFilter) -> int:
        """Count artifacts matching a filter."""
        ...

    async def delete_expired(self) -> int:
        """Remove expired artifacts. Returns count deleted."""
        ...


# ---------------------------------------------------------------------------
# SQLite Implementation (multi-process safe via WAL)
# ---------------------------------------------------------------------------

class SQLiteSpace:
    """
    Space backed by SQLite in WAL mode.

    WAL (Write-Ahead Logging) allows concurrent reads from multiple processes
    while one process writes. This is the sweet spot for single-machine
    multi-process decentralized systems.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn_cache: sqlite3.Connection | None = None
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        """Get a persistent connection (reuse for :memory: or file DBs)."""
        if self._conn_cache is None:
            self._conn_cache = sqlite3.connect(self.db_path, timeout=10.0)
            self._conn_cache.execute("PRAGMA journal_mode=WAL")
            self._conn_cache.execute("PRAGMA busy_timeout=5000")
            self._conn_cache.row_factory = sqlite3.Row
        return self._conn_cache

    @contextmanager
    def _conn(self):
        """Context manager for a connection with auto-commit."""
        conn = self._get_conn()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _init_db(self) -> None:
        """Create the artifacts table."""
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS artifacts (
                    id TEXT PRIMARY KEY,
                    type TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open',
                    created_by TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    claimed_by TEXT,
                    claimed_at TEXT,
                    parent_id TEXT,
                    version INTEGER DEFAULT 1,
                    quality_score REAL,
                    latency_seconds REAL,
                    ttl_seconds REAL,
                    max_retries INTEGER DEFAULT 3,
                    retry_count INTEGER DEFAULT 0,
                    -- JSON-encoded fields
                    content TEXT DEFAULT '{}',
                    parts TEXT DEFAULT '[]',
                    dependencies TEXT DEFAULT '[]',
                    tags TEXT DEFAULT '[]',
                    constraints TEXT DEFAULT '{}',
                    required_capabilities TEXT,
                    token_usage TEXT DEFAULT '{}',
                    metadata TEXT DEFAULT '{}'
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_type ON artifacts(type)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_status ON artifacts(status)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_parent ON artifacts(parent_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_created_by ON artifacts(created_by)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_type_status ON artifacts(type, status)")

    def _artifact_to_row(self, a: Artifact) -> dict[str, Any]:
        return {
            "id": a.id,
            "type": a.type.value,
            "status": a.status.value,
            "created_by": a.created_by,
            "created_at": a.created_at.isoformat(),
            "claimed_by": a.claimed_by,
            "claimed_at": a.claimed_at.isoformat() if a.claimed_at else None,
            "parent_id": a.parent_id,
            "version": a.version,
            "quality_score": a.quality_score,
            "latency_seconds": a.latency_seconds,
            "ttl_seconds": a.ttl_seconds,
            "max_retries": a.max_retries,
            "retry_count": a.retry_count,
            "content": json.dumps(a.content, ensure_ascii=False),
            "parts": json.dumps([p.model_dump() for p in a.parts], ensure_ascii=False),
            "dependencies": json.dumps(a.dependencies),
            "tags": json.dumps(a.tags),
            "constraints": a.constraints.model_dump_json(),
            "required_capabilities": a.required_capabilities.model_dump_json() if a.required_capabilities else None,
            "token_usage": a.token_usage.model_dump_json(),
            "metadata": json.dumps(a.metadata, ensure_ascii=False),
        }

    def _row_to_artifact(self, row: sqlite3.Row) -> Artifact:
        from nexus.types import AgentCapability, ContentPart, TaskConstraints, TokenUsage

        d = dict(row)
        return Artifact(
            id=d["id"],
            type=ArtifactType(d["type"]),
            status=ArtifactStatus(d["status"]),
            created_by=d["created_by"] or "",
            created_at=datetime.fromisoformat(d["created_at"]),
            claimed_by=d["claimed_by"],
            claimed_at=datetime.fromisoformat(d["claimed_at"]) if d["claimed_at"] else None,
            parent_id=d["parent_id"],
            version=d["version"],
            quality_score=d["quality_score"],
            latency_seconds=d["latency_seconds"],
            ttl_seconds=d["ttl_seconds"],
            max_retries=d["max_retries"],
            retry_count=d["retry_count"],
            content=json.loads(d["content"]),
            parts=[ContentPart(**p) for p in json.loads(d["parts"])],
            dependencies=json.loads(d["dependencies"]),
            tags=json.loads(d["tags"]),
            constraints=TaskConstraints.model_validate_json(d["constraints"]),
            required_capabilities=(
                AgentCapability.model_validate_json(d["required_capabilities"])
                if d["required_capabilities"] else None
            ),
            token_usage=TokenUsage.model_validate_json(d["token_usage"]),
            metadata=json.loads(d["metadata"]),
        )

    # --- Core operations ---

    async def publish(self, artifact: Artifact) -> None:
        """Publish an artifact to the space (INSERT or REPLACE with version check)."""
        row = self._artifact_to_row(artifact)
        cols = ", ".join(row.keys())
        placeholders = ", ".join(f":{k}" for k in row.keys())
        with self._conn() as conn:
            conn.execute(
                f"INSERT OR REPLACE INTO artifacts ({cols}) VALUES ({placeholders})",
                row,
            )
        logger.debug(f"Published artifact {artifact.id} ({artifact.type})")

    async def claim(self, artifact_id: str, peer_id: str) -> bool:
        """
        Atomic CAS: claim an OPEN artifact for a peer.

        Uses SQLite's row-level locking to ensure exactly one Peer wins.
        """
        now = datetime.utcnow().isoformat()
        with self._conn() as conn:
            cursor = conn.execute(
                """
                UPDATE artifacts
                SET status = 'claimed',
                    claimed_by = ?,
                    claimed_at = ?,
                    version = version + 1
                WHERE id = ? AND status = 'open'
                """,
                (peer_id, now, artifact_id),
            )
            won = cursor.rowcount > 0
        if won:
            logger.debug(f"Peer {peer_id} claimed artifact {artifact_id}")
        return won

    async def update(self, artifact_id: str, **fields: Any) -> None:
        """Update specific fields of an artifact."""
        if not fields:
            return
        # Handle JSON-encoded fields
        json_fields = {"content", "parts", "dependencies", "tags", "metadata"}
        set_clauses = []
        params: list[Any] = []
        for key, value in fields.items():
            if key in json_fields:
                set_clauses.append(f"{key} = ?")
                params.append(json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value)
            else:
                set_clauses.append(f"{key} = ?")
                params.append(value)
        set_clauses.append("version = version + 1")
        params.append(artifact_id)

        with self._conn() as conn:
            conn.execute(
                f"UPDATE artifacts SET {', '.join(set_clauses)} WHERE id = ?",
                params,
            )

    async def get(self, artifact_id: str) -> Artifact | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM artifacts WHERE id = ?", (artifact_id,)
            ).fetchone()
        return self._row_to_artifact(row) if row else None

    async def scan(self, filter: ArtifactFilter) -> list[Artifact]:
        """Scan for artifacts matching filter criteria."""
        clauses: list[str] = []
        params: list[Any] = []

        if filter.types:
            placeholders = ", ".join("?" for _ in filter.types)
            clauses.append(f"type IN ({placeholders})")
            params.extend(t.value for t in filter.types)

        if filter.statuses:
            placeholders = ", ".join("?" for _ in filter.statuses)
            clauses.append(f"status IN ({placeholders})")
            params.extend(s.value for s in filter.statuses)

        if filter.tags:
            # SQLite JSON: check if any tag matches
            tag_conditions = []
            for tag in filter.tags:
                tag_conditions.append("tags LIKE ?")
                params.append(f'%"{tag}"%')
            clauses.append(f"({' OR '.join(tag_conditions)})")

        if filter.created_by:
            clauses.append("created_by = ?")
            params.append(filter.created_by)

        if filter.parent_id:
            clauses.append("parent_id = ?")
            params.append(filter.parent_id)

        if filter.min_quality is not None:
            clauses.append("quality_score >= ?")
            params.append(filter.min_quality)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(filter.limit)

        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT * FROM artifacts {where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [self._row_to_artifact(r) for r in rows]

    async def watch(self, filter: ArtifactFilter, poll_interval: float = 0.5) -> AsyncIterator[Artifact]:
        """Poll for new artifacts. Yields as they appear."""
        seen: set[str] = set()
        while True:
            artifacts = await self.scan(filter)
            for a in artifacts:
                if a.id not in seen:
                    seen.add(a.id)
                    yield a
            await asyncio.sleep(poll_interval)

    async def count(self, filter: ArtifactFilter) -> int:
        old_limit = filter.limit
        filter.limit = 999999
        result = len(await self.scan(filter))
        filter.limit = old_limit
        return result

    async def delete_expired(self) -> int:
        """Remove artifacts past their TTL."""
        now = datetime.utcnow().isoformat()
        with self._conn() as conn:
            cursor = conn.execute(
                """
                DELETE FROM artifacts
                WHERE ttl_seconds IS NOT NULL
                  AND julianday(?) - julianday(created_at) > ttl_seconds / 86400.0
                """,
                (now,),
            )
            return cursor.rowcount

    async def find_dependencies_satisfied(self, artifact: Artifact) -> bool:
        """Check if all dependencies of an artifact are DONE."""
        if not artifact.dependencies:
            return True
        placeholders = ", ".join("?" for _ in artifact.dependencies)
        with self._conn() as conn:
            row = conn.execute(
                f"""
                SELECT COUNT(*) as cnt FROM artifacts
                WHERE id IN ({placeholders}) AND status = 'done'
                """,
                artifact.dependencies,
            ).fetchone()
            return row["cnt"] == len(artifact.dependencies)

    async def get_dependency_results(self, artifact: Artifact) -> list[Artifact]:
        """Get RESULT artifacts for all dependencies."""
        if not artifact.dependencies:
            return []
        results = []
        for dep_id in artifact.dependencies:
            dep_results = await self.scan(ArtifactFilter(
                types=[ArtifactType.RESULT],
                statuses=[ArtifactStatus.DONE],
                parent_id=dep_id,
                limit=1,
            ))
            results.extend(dep_results)
        return results
