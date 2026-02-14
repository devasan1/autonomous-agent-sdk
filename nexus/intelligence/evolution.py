"""
Evolution — strategy selection with exploration-exploitation balance.

When a Peer faces a task, it consults the knowledge pyramid:
  1. Principles (high-level guidance)
  2. Strategies (proven approaches)
  3. Traces (raw examples)

Selection is NOT argmax — it's weighted random sampling to preserve
exploration. Good strategies are chosen more often, but novel approaches
still get tried, maintaining diversity in the swarm.

This is Darwinian selection without central control:
  - Variation: Peers can improvise new strategies
  - Selection: High-quality traces propagate through the pyramid
  - Heredity: Strategies pass knowledge across Peers via Space
"""

from __future__ import annotations

import logging
import random
from typing import Any

from nexus.core.artifact import Artifact, ArtifactStatus, ArtifactType
from nexus.core.space import ArtifactFilter

logger = logging.getLogger("nexus.evolution")


class StrategyEvolver:
    """
    Selects and adapts strategies for task execution.

    The key insight: we DON'T pick the best strategy. We sample from a
    weighted distribution where better strategies are more likely but
    not guaranteed. This maintains exploration.
    """

    def __init__(
        self,
        exploration_rate: float = 0.15,  # Probability of pure exploration
        quality_exponent: float = 2.0,   # How much to prefer high-quality
    ) -> None:
        self.exploration_rate = exploration_rate
        self.quality_exponent = quality_exponent

    async def select_strategy(
        self,
        space: Any,
        task: Artifact,
        peer_capabilities: Any = None,
    ) -> dict[str, Any]:
        """
        Select a strategy for executing a task.

        Returns a dict with:
          - principles: list of relevant high-level principles
          - strategy: the selected strategy steps (or empty for exploration)
          - traces: relevant past traces for reference
          - mode: "exploit" or "explore"
        """
        domain = self._infer_domain(task)

        # 1. Fetch principles (highest level — always include)
        principles = await space.scan(ArtifactFilter(
            types=[ArtifactType.PRINCIPLE],
            tags=[domain] if domain != "general" else None,
            statuses=[ArtifactStatus.DONE],
            limit=5,
        ))

        # 2. Decide: explore or exploit?
        if random.random() < self.exploration_rate:
            # EXPLORE: improvise a new approach
            logger.debug(f"🧪 Evolution: exploring new strategy for '{domain}'")
            return {
                "principles": [p.content.get("principle", "") for p in principles],
                "strategy": [],
                "traces": [],
                "mode": "explore",
            }

        # 3. EXPLOIT: sample from known strategies
        strategies = await space.scan(ArtifactFilter(
            types=[ArtifactType.STRATEGY],
            tags=[domain] if domain != "general" else None,
            statuses=[ArtifactStatus.DONE],
            min_quality=0.3,
            limit=20,
        ))

        if not strategies:
            # No strategies yet — fall back to traces
            traces = await space.scan(ArtifactFilter(
                types=[ArtifactType.TRACE],
                statuses=[ArtifactStatus.DONE],
                min_quality=0.5,
                limit=10,
            ))
            if traces:
                chosen_trace = self._weighted_sample(traces)
                return {
                    "principles": [p.content.get("principle", "") for p in principles],
                    "strategy": chosen_trace.content.get("strategy", []),
                    "traces": [chosen_trace.content],
                    "mode": "exploit_trace",
                }
            return {
                "principles": [p.content.get("principle", "") for p in principles],
                "strategy": [],
                "traces": [],
                "mode": "explore",
            }

        # Weighted random selection
        chosen = self._weighted_sample(strategies)
        logger.debug(
            f"📋 Evolution: selected strategy from '{chosen.content.get('domain', '?')}' "
            f"(confidence={chosen.quality_score:.2f})"
        )

        return {
            "principles": [p.content.get("principle", "") for p in principles],
            "strategy": chosen.content.get("steps", []),
            "traces": [],
            "mode": "exploit",
        }

    def _weighted_sample(self, artifacts: list[Artifact]) -> Artifact:
        """
        Sample one artifact, weighted by quality score.

        Higher quality → higher probability, but NOT deterministic.
        quality_exponent controls the sharpness of the distribution.
        """
        weights = []
        for a in artifacts:
            q = a.quality_score or 0.5
            weights.append(q ** self.quality_exponent)

        total = sum(weights)
        if total == 0:
            return random.choice(artifacts)

        # Weighted random choice
        r = random.random() * total
        cumulative = 0.0
        for i, w in enumerate(weights):
            cumulative += w
            if r <= cumulative:
                return artifacts[i]
        return artifacts[-1]

    def build_strategy_prompt(self, context: dict[str, Any]) -> str:
        """
        Build a prompt section that injects collective knowledge
        into the Peer's system prompt.
        """
        parts = []

        principles = context.get("principles", [])
        if principles:
            parts.append("## Guiding Principles (learned from collective experience)")
            for p in principles:
                if p:
                    parts.append(f"- {p}")

        strategy = context.get("strategy", [])
        if strategy:
            parts.append("\n## Recommended Strategy")
            for i, step in enumerate(strategy, 1):
                parts.append(f"{i}. {step}")

        mode = context.get("mode", "explore")
        if mode == "explore":
            parts.append("\n*No proven strategy exists yet — be creative and try new approaches.*")

        return "\n".join(parts)

    def _infer_domain(self, task: Artifact) -> str:
        """Infer the domain from a task artifact."""
        if task.tags:
            return task.tags[0]
        desc = task.content.get("description", "").lower()
        keywords = ["write", "research", "code", "analyze", "review",
                     "design", "test", "debug", "translate", "summarize"]
        for kw in keywords:
            if kw in desc:
                return kw
        return "general"
