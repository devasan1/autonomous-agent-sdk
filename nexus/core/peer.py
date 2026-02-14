"""
Peer — the autonomous node in the decentralized agent cluster.

A Peer is a fully self-governing entity. Nobody tells it what to do.
It runs a perpetual sense→decide→act→publish loop, scanning the shared
Space for work it can contribute to.

Key differences from the old Agent:
  - Self-driven: runs its own event loop, no external scheduler
  - Space-mediated: interacts only via Artifacts, never calls other Peers
  - Learning: records traces, consults strategies, evolves over time
  - Resilient: any Peer can crash without affecting others

The ReAct execution loop (Think→Act→Observe) is preserved from Agent,
but wrapped in the autonomous lifecycle.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from nexus.core.artifact import (
    Artifact,
    ArtifactStatus,
    ArtifactType,
    result_artifact,
    trace_artifact,
)
from nexus.core.message import Conversation, Message
from nexus.core.space import ArtifactFilter, Space
from nexus.types import AgentCapability, AgentCard, TokenUsage, new_id

logger = logging.getLogger("nexus.peer")


# ---------------------------------------------------------------------------
# Tool system (reused from Agent with minimal changes)
# ---------------------------------------------------------------------------

class ToolDefinition(BaseModel):
    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class PeerTool:
    """Wraps a callable as a tool the Peer can invoke via LLM function calling."""

    def __init__(self, func: Callable[..., Any], name: str | None = None, description: str | None = None) -> None:
        self.func = func
        self.name = name or func.__name__
        self.description = description or (func.__doc__ or "").strip()
        self.is_async = inspect.iscoroutinefunction(func)
        self._schema = self._extract_schema()

    def _extract_schema(self) -> dict[str, Any]:
        sig = inspect.signature(self.func)
        properties: dict[str, Any] = {}
        required: list[str] = []
        type_map = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}
        for pname, param in sig.parameters.items():
            if pname in ("self", "cls"):
                continue
            prop: dict[str, Any] = {"type": type_map.get(param.annotation, "string")}
            if param.default == inspect.Parameter.empty:
                required.append(pname)
            else:
                prop["default"] = param.default
            properties[pname] = prop
        return {"type": "object", "properties": properties, "required": required}

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self._schema},
        }

    async def __call__(self, **kwargs: Any) -> Any:
        if self.is_async:
            return await self.func(**kwargs)
        return self.func(**kwargs)


def tool(name: str | None = None, description: str | None = None) -> Callable[[Callable[..., Any]], PeerTool]:
    """Decorator to convert a function into a PeerTool."""
    def decorator(func: Callable[..., Any]) -> PeerTool:
        return PeerTool(func, name=name, description=description)
    return decorator


# ---------------------------------------------------------------------------
# Peer Hooks
# ---------------------------------------------------------------------------

class PeerHooks(BaseModel):
    """Lifecycle callbacks for Peer events."""
    class Config:
        arbitrary_types_allowed = True

    on_wake: Callable[[str], Any] | None = None          # Peer started
    on_claim: Callable[[str, Artifact], Any] | None = None  # Claimed a task
    on_complete: Callable[[str, Artifact, Artifact], Any] | None = None  # task, result
    on_error: Callable[[str, Artifact, Exception], Any] | None = None
    on_idle: Callable[[str], Any] | None = None           # Nothing to do
    on_sleep: Callable[[str], Any] | None = None          # Shutting down


# ---------------------------------------------------------------------------
# Peer
# ---------------------------------------------------------------------------

class Peer:
    """
    An autonomous node in the decentralized agent cluster.

    Usage:
        peer = Peer(
            "researcher",
            instructions="You find and synthesize information.",
            capabilities=AgentCapability(research=0.9),
            tools=[web_search],
            model_provider=provider,
        )
        # Attach to a Space and run forever
        peer.space = space
        await peer.run_forever()
    """

    def __init__(
        self,
        name: str,
        instructions: str | Callable[[], str] = "You are a helpful assistant.",
        capabilities: AgentCapability | None = None,
        tools: Sequence[PeerTool | Callable[..., Any]] = (),
        model: str | None = None,
        model_provider: Any | None = None,
        hooks: PeerHooks | None = None,
        max_iterations: int = 10,
        idle_interval: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.id = new_id()
        self.name = name
        self._instructions = instructions
        self.capabilities = capabilities or AgentCapability()
        self._model_name = model
        self.model_provider = model_provider
        self.hooks = hooks or PeerHooks()
        self.max_iterations = max_iterations
        self.idle_interval = idle_interval
        self.metadata = metadata or {}

        # Tools
        self._tools: dict[str, PeerTool] = {}
        for t in tools:
            if isinstance(t, PeerTool):
                self._tools[t.name] = t
            elif callable(t):
                wrapped = PeerTool(t)
                self._tools[wrapped.name] = wrapped

        # Runtime
        self._total_usage = TokenUsage()
        self._task_count = 0
        self.alive = False
        self.space: Space | None = None

        # Interest pattern: what artifacts this Peer looks for
        self._interest_filter = ArtifactFilter(
            types=[ArtifactType.TASK],
            statuses=[ArtifactStatus.OPEN],
            limit=10,
        )

    @property
    def instructions(self) -> str:
        if callable(self._instructions):
            return self._instructions()
        return self._instructions

    @property
    def tools(self) -> list[PeerTool]:
        return list(self._tools.values())

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def add_tool(self, tool: PeerTool | Callable[..., Any]) -> None:
        if not isinstance(tool, PeerTool):
            tool = PeerTool(tool)
        self._tools[tool.name] = tool

    # ------------------------------------------------------------------
    # The Autonomous Loop — the soul of decentralized behavior
    # ------------------------------------------------------------------

    async def run_forever(self) -> None:
        """
        The main autonomous loop.

        Sense → Decide → Claim → Execute → Publish → Repeat

        This is ALL a Peer does. No scheduler, no router, no orchestrator.
        Complex behavior emerges from this simple loop running on every Peer.
        """
        if not self.space:
            raise RuntimeError(f"Peer '{self.name}' has no Space attached.")
        if not self.model_provider:
            raise RuntimeError(f"Peer '{self.name}' has no model_provider.")

        self.alive = True
        logger.info(f"🟢 Peer [{self.name}] ({self.id}) awakened")

        if self.hooks.on_wake:
            self.hooks.on_wake(self.id)

        try:
            while self.alive:
                # 1. SENSE: scan the shared space for open tasks
                candidates = await self.space.scan(self._interest_filter)

                # Filter to tasks whose dependencies are satisfied
                ready: list[Artifact] = []
                for artifact in candidates:
                    if await self.space.find_dependencies_satisfied(artifact):
                        ready.append(artifact)

                # 2. DECIDE: pick the best task for me
                chosen = await self._decide(ready)

                if not chosen:
                    # Nothing to do — idle
                    if self.hooks.on_idle:
                        self.hooks.on_idle(self.id)
                    await asyncio.sleep(self.idle_interval)
                    continue

                # 3. CLAIM: optimistic concurrency (CAS)
                won = await self.space.claim(chosen.id, self.id)
                if not won:
                    # Another Peer was faster — no problem, try again
                    logger.debug(f"[{self.name}] Lost claim race for {chosen.id}")
                    continue

                logger.info(f"🎯 [{self.name}] Claimed task: {chosen.content.get('description', chosen.id)[:80]}")
                if self.hooks.on_claim:
                    self.hooks.on_claim(self.id, chosen)

                # 4. EXECUTE: run the ReAct loop
                try:
                    await self.space.update(chosen.id, status=ArtifactStatus.WORKING.value)
                    start_time = time.time()

                    result = await self._execute(chosen)

                    elapsed = time.time() - start_time

                    # 5. PUBLISH result
                    await self.space.publish(result)

                    # Mark task as done
                    await self.space.update(
                        chosen.id,
                        status=ArtifactStatus.DONE.value,
                        quality_score=result.quality_score,
                        latency_seconds=elapsed,
                    )

                    # 6. PUBLISH trace (for collective learning)
                    trace = self._make_trace(chosen, result, elapsed)
                    await self.space.publish(trace)

                    self._task_count += 1
                    logger.info(f"✅ [{self.name}] Completed task {chosen.id} in {elapsed:.1f}s")

                    if self.hooks.on_complete:
                        self.hooks.on_complete(self.id, chosen, result)

                except Exception as exc:
                    logger.error(f"❌ [{self.name}] Failed task {chosen.id}: {exc}")
                    await self.space.update(
                        chosen.id,
                        status=ArtifactStatus.FAILED.value,
                        metadata=json.dumps({"error": str(exc)}),
                    )
                    if self.hooks.on_error:
                        self.hooks.on_error(self.id, chosen, exc)

                    # Auto-retry if possible
                    artifact = await self.space.get(chosen.id)
                    if artifact and artifact.can_retry:
                        await self.space.update(
                            chosen.id,
                            status=ArtifactStatus.OPEN.value,
                            claimed_by=None,
                            retry_count=artifact.retry_count + 1,
                        )

        finally:
            self.alive = False
            if self.hooks.on_sleep:
                self.hooks.on_sleep(self.id)
            logger.info(f"🔴 Peer [{self.name}] ({self.id}) sleeping")

    async def run_once(self) -> Artifact | None:
        """Execute exactly one task cycle (for testing / single-shot use)."""
        if not self.space or not self.model_provider:
            raise RuntimeError("Peer needs both space and model_provider")

        candidates = await self.space.scan(self._interest_filter)
        ready = [a for a in candidates if await self.space.find_dependencies_satisfied(a)]
        chosen = await self._decide(ready)
        if not chosen:
            return None

        won = await self.space.claim(chosen.id, self.id)
        if not won:
            return None

        await self.space.update(chosen.id, status=ArtifactStatus.WORKING.value)
        start_time = time.time()
        result = await self._execute(chosen)
        elapsed = time.time() - start_time

        await self.space.publish(result)
        await self.space.update(
            chosen.id,
            status=ArtifactStatus.DONE.value,
            quality_score=result.quality_score,
            latency_seconds=elapsed,
        )
        trace = self._make_trace(chosen, result, elapsed)
        await self.space.publish(trace)
        return result

    def stop(self) -> None:
        """Signal the Peer to stop after current task."""
        self.alive = False

    # ------------------------------------------------------------------
    # Decision Making — local intelligence
    # ------------------------------------------------------------------

    async def _decide(self, candidates: list[Artifact]) -> Artifact | None:
        """
        Decide which task to work on.

        Scoring factors:
        1. Capability match (cosine similarity)
        2. Historical strategy availability (do I know how to do this?)
        3. Task priority (from metadata)
        """
        if not candidates:
            return None

        scored: list[tuple[float, Artifact]] = []
        for artifact in candidates:
            score = self._score_task(artifact)
            scored.append((score, artifact))

        scored.sort(key=lambda x: x[0], reverse=True)

        # Take the highest-scoring task (with some randomness for exploration)
        best_score, best = scored[0]
        if best_score < 0.1:
            # Too low capability match — skip
            return None
        return best

    def _score_task(self, artifact: Artifact) -> float:
        """Score how well this Peer fits a task (0.0 - 1.0)."""
        score = 0.5  # Base score — any peer can attempt any task

        # Capability match
        if artifact.required_capabilities:
            cap_sim = self.capabilities.cosine_similarity(artifact.required_capabilities)
            score = 0.3 + 0.7 * cap_sim  # 30% base + 70% capability match

        # Tag match boost
        if artifact.tags:
            my_skills = set(self.tool_names) | {self.name.lower()}
            overlap = len(set(artifact.tags) & my_skills)
            if overlap > 0:
                score = min(1.0, score + 0.1 * overlap)

        # Priority boost
        priority = artifact.metadata.get("priority", 0)
        score = min(1.0, score + 0.05 * priority)

        return score

    # ------------------------------------------------------------------
    # Execution — the ReAct loop (preserved from Agent)
    # ------------------------------------------------------------------

    async def _execute(self, task_artifact: Artifact) -> Artifact:
        """
        Execute a task artifact through the ReAct loop.

        Returns a RESULT artifact.
        """
        # Build conversation from task
        conversation = Conversation()
        conversation.append(Message.system(self._build_system_prompt(task_artifact)))
        conversation.append(Message.user(self._build_task_prompt(task_artifact)))

        total_usage = TokenUsage()

        for iteration in range(self.max_iterations):
            # THINK: call LLM
            openai_tools = [t.to_openai_tool() for t in self.tools] if self.tools else None

            response = await self.model_provider.chat(
                messages=conversation.to_openai_messages(),
                tools=openai_tools,
            )

            usage = response.get("usage", TokenUsage())
            if isinstance(usage, dict):
                usage = TokenUsage(**usage)
            total_usage = total_usage + usage
            self._total_usage = self._total_usage + usage

            assistant_msg = response["message"]
            conversation.append(assistant_msg)

            # ACT: handle tool calls or final answer
            if assistant_msg.tool_calls:
                for tool_call in assistant_msg.tool_calls:
                    func_info = tool_call.get("function", {})
                    tool_name = func_info.get("name", "")
                    args_str = func_info.get("arguments", "{}")

                    tool_obj = self._tools.get(tool_name)
                    if not tool_obj:
                        result_str = f"Error: Tool '{tool_name}' not found."
                    else:
                        try:
                            args = json.loads(args_str) if isinstance(args_str, str) else args_str
                            result_val = await tool_obj(**args)
                            result_str = str(result_val) if not isinstance(result_val, str) else result_val
                        except Exception as exc:
                            result_str = f"Error: {exc}"

                    conversation.append(
                        Message.tool_result(result_str, tool_call_id=tool_call.get("id", ""))
                    )
            else:
                # Final answer
                return result_artifact(
                    parent_id=task_artifact.id,
                    content_text=assistant_msg.content or "",
                    created_by=self.id,
                    token_usage=total_usage,
                )

        # Max iterations — return what we have
        last = conversation.last
        return result_artifact(
            parent_id=task_artifact.id,
            content_text=last.content if last else "",
            created_by=self.id,
            token_usage=total_usage,
            data={"max_iterations_reached": True},
        )

    def _build_system_prompt(self, task_artifact: Artifact) -> str:
        """Build the system prompt, including strategy/principle context."""
        parts = [self.instructions]

        # TODO: In Phase 6, query Space for relevant strategies/principles
        # and inject them here for collective intelligence

        return "\n\n".join(parts)

    def _build_task_prompt(self, task_artifact: Artifact) -> str:
        """Build the user prompt from a task artifact."""
        parts = []

        description = task_artifact.content.get("description", "")
        if description:
            parts.append(description)

        input_data = task_artifact.content.get("input_data")
        if input_data:
            parts.append(f"\n**Input data:**\n```json\n{json.dumps(input_data, ensure_ascii=False, indent=2)}\n```")

        # Inject dependency results as context
        dep_results = task_artifact.content.get("dependency_results")
        if dep_results:
            parts.append("\n**Context from previous steps:**")
            for dep in dep_results:
                parts.append(f"- {dep}")

        return "\n".join(parts) if parts else "Please complete the assigned task."

    # ------------------------------------------------------------------
    # Trace recording — the foundation of collective intelligence
    # ------------------------------------------------------------------

    def _make_trace(self, task: Artifact, result: Artifact, elapsed: float) -> Artifact:
        """Record execution experience as a TRACE artifact."""
        return trace_artifact(
            parent_id=task.id,
            created_by=self.id,
            task_pattern=task.content.get("description", "")[:100],
            strategy=self._infer_strategy(task),
            tools_used=[t.name for t in self.tools],
            quality_score=result.quality_score or 0.5,
            token_usage=result.token_usage,
            latency_seconds=elapsed,
            context={
                "peer_name": self.name,
                "capabilities": self.capabilities.model_dump(),
                "tags": task.tags,
            },
        )

    def _infer_strategy(self, task: Artifact) -> list[str]:
        """Infer the strategy steps used (simplified — will be enhanced in Phase 6)."""
        steps = ["received_task"]
        if self.tools:
            steps.append(f"used_tools:[{','.join(self.tool_names)}]")
        steps.append("llm_reasoning")
        steps.append("produced_result")
        return steps

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------

    def to_agent_card(self) -> AgentCard:
        return AgentCard(
            agent_id=self.id,
            name=self.name,
            description=self.instructions[:200] if isinstance(self._instructions, str) else "",
            capabilities=self.capabilities,
            skills=[t.name for t in self.tools],
            tools=[t.name for t in self.tools],
            metadata=self.metadata,
        )

    def __repr__(self) -> str:
        return f"Peer(id={self.id!r}, name={self.name!r}, tools={self.tool_names})"
