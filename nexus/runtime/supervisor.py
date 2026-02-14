"""
Supervisor — process lifecycle manager for the Peer swarm.

This is the ONLY "centralized" component, and it does NOT participate in
business logic. It only:
  1. Spawns Peer processes
  2. Monitors health (restarts crashed Peers)
  3. Provides the user-facing `swarm()` API

The Supervisor knows nothing about tasks, routing, or strategies.
It's like a systemd for Peers — it keeps processes alive, nothing more.
"""

from __future__ import annotations

import asyncio
import logging
import signal
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any

from nexus.core.artifact import (
    Artifact,
    ArtifactStatus,
    ArtifactType,
    task_artifact,
)
from nexus.core.space import ArtifactFilter
from nexus.core.peer import Peer
from nexus.core.space import SQLiteSpace, Space
from nexus.intelligence.crystallizer import Crystallizer
from nexus.intelligence.evolution import StrategyEvolver
from nexus.protocol.gossip import GossipAgent, PeerInfo

logger = logging.getLogger("nexus.supervisor")


class Swarm:
    """
    A running cluster of Peers sharing a Space.

    Usage:
        async with swarm(researcher, writer, reviewer) as cluster:
            result = await cluster.submit("Write a blog post")
    """

    def __init__(
        self,
        peers: list[Peer],
        space: Space,
        model: str | None = None,
        crystallizer: Crystallizer | None = None,
        evolver: StrategyEvolver | None = None,
    ) -> None:
        self.peers = peers
        self.space = space
        self._default_model = model
        self.crystallizer = crystallizer or Crystallizer()
        self.evolver = evolver or StrategyEvolver()
        self._tasks: list[asyncio.Task] = []
        self._gossip_agents: list[GossipAgent] = []

    async def start(self) -> None:
        """Start all Peers as concurrent asyncio tasks."""
        logger.info(f"🐝 Swarm starting with {len(self.peers)} peers")

        for peer in self.peers:
            # Auto-create model provider from string if needed
            if peer.model_provider is None and peer._model_name:
                from nexus.api import _create_provider
                peer.model_provider = _create_provider(peer._model_name)
            elif peer.model_provider is None and self._default_model:
                from nexus.api import _create_provider
                peer.model_provider = _create_provider(self._default_model)

            # Attach space to each peer
            peer.space = self.space

            # Wire up the strategy evolver into the peer's system prompt builder
            self._enhance_peer_with_intelligence(peer)

            # Start peer loop
            task = asyncio.create_task(
                peer.run_forever(),
                name=f"peer-{peer.name}",
            )
            self._tasks.append(task)

            # Start gossip agent
            info = PeerInfo(
                peer_id=peer.id,
                name=peer.name,
                capabilities=peer.capabilities,
            )
            gossip = GossipAgent(info)
            self._gossip_agents.append(gossip)
            gossip_task = asyncio.create_task(
                gossip.run(self.space),
                name=f"gossip-{peer.name}",
            )
            self._tasks.append(gossip_task)

        logger.info(f"🐝 Swarm is live: [{', '.join(p.name for p in self.peers)}]")

    async def stop(self) -> None:
        """Gracefully stop all Peers."""
        logger.info("🐝 Swarm shutting down...")

        # Signal all peers to stop
        for peer in self.peers:
            peer.stop()
        for gossip in self._gossip_agents:
            gossip.stop()

        # Wait for tasks to finish (with timeout)
        if self._tasks:
            done, pending = await asyncio.wait(self._tasks, timeout=10.0)
            for task in pending:
                task.cancel()

        self._tasks.clear()
        logger.info("🐝 Swarm stopped")

    async def submit(
        self,
        prompt: str,
        *,
        tags: list[str] | None = None,
        timeout: float = 120.0,
        **kwargs: Any,
    ) -> str:
        """
        Submit a task to the swarm and wait for a result.

        The task is published as an Artifact. Peers autonomously sense,
        claim, and execute it. We poll for the result.
        """
        # Create and publish the task artifact
        artifact = task_artifact(
            description=prompt,
            tags=tags or [],
            **kwargs,
        )
        await self.space.publish(artifact)
        logger.info(f"📋 Submitted task: {prompt[:80]}...")

        # Poll for result
        deadline = asyncio.get_event_loop().time() + timeout
        while asyncio.get_event_loop().time() < deadline:
            # Check if task is done
            task = await self.space.get(artifact.id)
            if task and task.status == ArtifactStatus.DONE:
                # Find the result artifact
                results = await self.space.scan(ArtifactFilter(
                    types=[ArtifactType.RESULT],
                    parent_id=artifact.id,
                    statuses=[ArtifactStatus.DONE],
                    limit=1,
                ))
                if results:
                    return results[0].content.get("text", "")

            if task and task.status == ArtifactStatus.FAILED:
                error = task.metadata.get("error", "Unknown error")
                raise RuntimeError(f"Task failed: {error}")

            await asyncio.sleep(0.5)

        raise TimeoutError(f"Task did not complete within {timeout}s")

    async def submit_many(
        self,
        prompts: list[str],
        *,
        timeout: float = 300.0,
    ) -> list[str]:
        """Submit multiple tasks and wait for all results."""
        tasks = []
        for prompt in prompts:
            tasks.append(self.submit(prompt, timeout=timeout))
        return await asyncio.gather(*tasks)

    async def crystallize(self) -> None:
        """Trigger knowledge crystallization (normally done by idle peers)."""
        if not self.peers:
            return
        provider = self.peers[0].model_provider
        if provider:
            await self.crystallizer.crystallize_strategies(self.space, provider)
            await self.crystallizer.crystallize_principles(self.space, provider)

    def _enhance_peer_with_intelligence(self, peer: Peer) -> None:
        """Wire up the strategy evolver to enhance the Peer's decision-making."""
        original_build_system = peer._build_system_prompt

        async def enhanced_system_prompt(task_artifact: Artifact) -> str:
            base = original_build_system(task_artifact)
            # Query collective knowledge
            context = await self.evolver.select_strategy(
                self.space, task_artifact, peer.capabilities
            )
            knowledge_section = self.evolver.build_strategy_prompt(context)
            if knowledge_section:
                return f"{base}\n\n{knowledge_section}"
            return base

        # Monkey-patch the system prompt builder
        # This is the bridge between individual Peer and collective intelligence
        peer._build_system_prompt_async = enhanced_system_prompt

    @property
    def peer_count(self) -> int:
        return len(self.peers)

    @property
    def status(self) -> dict[str, Any]:
        return {
            "peers": [
                {"name": p.name, "id": p.id, "alive": p.alive}
                for p in self.peers
            ],
            "tasks_running": len([t for t in self._tasks if not t.done()]),
        }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@asynccontextmanager
async def swarm(
    *peers: Peer,
    model: str | None = None,
    space: Space | None = None,
    db_path: str = "nexus_swarm.db",
) -> AsyncIterator[Swarm]:
    """
    Create and manage a decentralized Peer swarm.

    Usage:
        async with swarm(peer1, peer2, peer3, model="gpt-4o") as cluster:
            result = await cluster.submit("Do something")

    Args:
        *peers: Peer instances to include in the swarm.
        model: Default LLM for peers without their own (e.g. "gpt-4o", "claude-sonnet-4-20250514").
        space: Optional pre-configured Space. Defaults to SQLiteSpace.
        db_path: Path for the SQLite database (if using default Space).
    """
    if space is None:
        space = SQLiteSpace(db_path)

    cluster = Swarm(list(peers), space, model=model)

    try:
        await cluster.start()
        yield cluster
    finally:
        await cluster.stop()
