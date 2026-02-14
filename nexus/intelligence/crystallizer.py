"""
Crystallizer — distills collective knowledge from execution traces.

The knowledge pyramid:
    Principle  ← crystallized from multiple Strategies
    Strategy   ← crystallized from multiple Traces
    Trace      ← raw execution records

Any idle Peer can act as a Crystallizer — there's no dedicated "knowledge
manager" node. This is a key property of the decentralized architecture.

How it works:
1. Scan Space for clusters of high-quality Traces with similar patterns
2. Use LLM to distill common patterns into a Strategy
3. When enough Strategies accumulate, distill into Principles
4. Publish results back to Space for all Peers to benefit
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from nexus.core.artifact import (
    Artifact,
    ArtifactStatus,
    ArtifactType,
    principle_artifact,
    strategy_artifact,
)
from nexus.core.space import ArtifactFilter

logger = logging.getLogger("nexus.crystallizer")


class Crystallizer:
    """
    Distills execution traces into reusable strategies and principles.

    Any Peer can run crystallization when idle. The process is idempotent —
    multiple Peers crystallizing the same traces produce similar results,
    which is fine (deduplication via content hash).
    """

    def __init__(
        self,
        min_traces_for_strategy: int = 5,
        min_strategies_for_principle: int = 3,
        min_quality_threshold: float = 0.6,
    ) -> None:
        self.min_traces_for_strategy = min_traces_for_strategy
        self.min_strategies_for_principle = min_strategies_for_principle
        self.min_quality_threshold = min_quality_threshold

    async def crystallize_strategies(
        self,
        space: Any,
        model_provider: Any,
        peer_id: str = "",
    ) -> list[Artifact]:
        """
        Scan for trace clusters and distill into strategies.

        Returns list of newly created Strategy artifacts.
        """
        # 1. Fetch high-quality traces
        traces = await space.scan(ArtifactFilter(
            types=[ArtifactType.TRACE],
            statuses=[ArtifactStatus.DONE],
            min_quality=self.min_quality_threshold,
            limit=100,
        ))

        if len(traces) < self.min_traces_for_strategy:
            return []

        # 2. Cluster traces by task_pattern
        clusters: dict[str, list[Artifact]] = defaultdict(list)
        for trace in traces:
            pattern = trace.content.get("task_pattern", "general")
            # Simple keyword-based clustering
            key = self._extract_domain(pattern)
            clusters[key].append(trace)

        # 3. For each cluster with enough traces, distill a strategy
        new_strategies = []
        for domain, cluster_traces in clusters.items():
            if len(cluster_traces) < self.min_traces_for_strategy:
                continue

            # Check if a strategy already exists for this domain
            existing = await space.scan(ArtifactFilter(
                types=[ArtifactType.STRATEGY],
                tags=[domain],
                limit=1,
            ))
            if existing:
                continue  # Already crystallized

            # Use LLM to distill the strategy
            strategy = await self._distill_strategy(
                model_provider, domain, cluster_traces
            )
            if strategy:
                artifact = strategy_artifact(
                    domain=domain,
                    steps=strategy["steps"],
                    created_by=peer_id,
                    evidence_count=len(cluster_traces),
                    confidence=strategy.get("confidence", 0.7),
                    source_traces=[t.id for t in cluster_traces],
                )
                await space.publish(artifact)
                new_strategies.append(artifact)
                logger.info(
                    f"💎 Crystallized strategy for '{domain}' "
                    f"from {len(cluster_traces)} traces"
                )

        return new_strategies

    async def crystallize_principles(
        self,
        space: Any,
        model_provider: Any,
        peer_id: str = "",
    ) -> list[Artifact]:
        """
        Distill strategies into high-level principles.
        """
        strategies = await space.scan(ArtifactFilter(
            types=[ArtifactType.STRATEGY],
            statuses=[ArtifactStatus.DONE],
            min_quality=self.min_quality_threshold,
            limit=50,
        ))

        if len(strategies) < self.min_strategies_for_principle:
            return []

        # Group strategies by domain prefix
        groups: dict[str, list[Artifact]] = defaultdict(list)
        for s in strategies:
            domain = s.content.get("domain", "general")
            base_domain = domain.split("_")[0]  # Group related domains
            groups[base_domain].append(s)

        new_principles = []
        for base_domain, group in groups.items():
            if len(group) < self.min_strategies_for_principle:
                continue

            existing = await space.scan(ArtifactFilter(
                types=[ArtifactType.PRINCIPLE],
                tags=[base_domain],
                limit=1,
            ))
            if existing:
                continue

            principle = await self._distill_principle(
                model_provider, base_domain, group
            )
            if principle:
                artifact = principle_artifact(
                    domain=base_domain,
                    principle=principle["text"],
                    created_by=peer_id,
                    evidence_count=sum(
                        s.content.get("evidence_count", 0) for s in group
                    ),
                    confidence=principle.get("confidence", 0.8),
                    source_strategies=[s.id for s in group],
                )
                await space.publish(artifact)
                new_principles.append(artifact)
                logger.info(
                    f"🏛️ Crystallized principle for '{base_domain}' "
                    f"from {len(group)} strategies"
                )

        return new_principles

    # --- Internal ---

    def _extract_domain(self, pattern: str) -> str:
        """Extract a domain key from a task pattern string."""
        pattern = pattern.lower().strip()
        # Simple keyword extraction
        keywords = ["write", "research", "code", "analyze", "review", "design",
                     "test", "debug", "translate", "summarize", "plan"]
        for kw in keywords:
            if kw in pattern:
                return kw
        return "general"

    async def _distill_strategy(
        self,
        model_provider: Any,
        domain: str,
        traces: list[Artifact],
    ) -> dict[str, Any] | None:
        """Use LLM to extract a reusable strategy from traces."""
        trace_summaries = []
        for t in traces[:10]:  # Limit to prevent context overflow
            summary = {
                "pattern": t.content.get("task_pattern", ""),
                "strategy": t.content.get("strategy", []),
                "tools": t.content.get("tools_used", []),
                "quality": t.quality_score,
            }
            trace_summaries.append(str(summary))

        prompt = f"""Analyze these {len(traces)} successful execution traces for the domain "{domain}".
Extract the common strategy pattern — what steps consistently lead to high quality results?

Traces:
{chr(10).join(trace_summaries)}

Respond in this exact JSON format:
{{"steps": ["step1", "step2", ...], "confidence": 0.0-1.0, "reasoning": "..."}}
"""
        try:
            response = await model_provider.chat(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            import json
            content = response["message"].content
            # Try to parse JSON from response
            start = content.find("{")
            end = content.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(content[start:end])
        except Exception as e:
            logger.warning(f"Strategy distillation failed: {e}")
        return None

    async def _distill_principle(
        self,
        model_provider: Any,
        domain: str,
        strategies: list[Artifact],
    ) -> dict[str, Any] | None:
        """Use LLM to distill strategies into a high-level principle."""
        strategy_summaries = []
        for s in strategies:
            summary = {
                "domain": s.content.get("domain", ""),
                "steps": s.content.get("steps", []),
                "evidence": s.content.get("evidence_count", 0),
                "confidence": s.quality_score,
            }
            strategy_summaries.append(str(summary))

        prompt = f"""Given these {len(strategies)} proven strategies in the "{domain}" domain,
distill ONE high-level principle that captures the essential wisdom.

Strategies:
{chr(10).join(strategy_summaries)}

Respond in this exact JSON format:
{{"text": "The principle in one clear sentence", "confidence": 0.0-1.0}}
"""
        try:
            response = await model_provider.chat(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            import json
            content = response["message"].content
            start = content.find("{")
            end = content.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(content[start:end])
        except Exception as e:
            logger.warning(f"Principle distillation failed: {e}")
        return None
