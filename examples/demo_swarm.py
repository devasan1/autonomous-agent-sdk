"""
Nexus 2.0 Demo — Decentralized Agent Swarm

This example shows the core API: 3 autonomous Peers collaborate
through a shared Space without any central orchestrator.

Usage:
    # Set your API key first:
    export OPENAI_API_KEY=sk-...

    python examples/demo_swarm.py
"""

import asyncio
import nexus
from nexus.core.space import SQLiteSpace


# ---------------------------------------------------------------------------
# Define tools
# ---------------------------------------------------------------------------

def web_search(query: str) -> str:
    """Search the web for information."""
    # Stub — replace with real search API
    return f"[Search results for '{query}']: AI agents are autonomous systems that can perceive, reason, and act. Key developments include multi-agent coordination, tool use, and emergent behavior in swarms."


def analyze_data(data: str) -> str:
    """Analyze data and provide insights."""
    return f"[Analysis]: The data shows key patterns: {data[:100]}..."


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main():
    # Create Peers — each is fully autonomous
    researcher = nexus.Peer(
        "researcher",
        instructions=(
            "You are a research specialist. You find, verify, and synthesize "
            "information from multiple sources. Be thorough and cite your findings."
        ),
        capabilities=nexus.Capabilities(research=0.9, reasoning=0.8),
        tools=[web_search],
    )

    writer = nexus.Peer(
        "writer",
        instructions=(
            "You are a skilled writer. You craft clear, engaging content based on "
            "provided research. Focus on structure, flow, and readability."
        ),
        capabilities=nexus.Capabilities(writing=0.9, creativity=0.8),
    )

    reviewer = nexus.Peer(
        "reviewer",
        instructions=(
            "You are a quality reviewer. You evaluate content for accuracy, "
            "clarity, and completeness. Provide specific, actionable feedback."
        ),
        capabilities=nexus.Capabilities(reasoning=0.9, writing=0.7),
    )

    # Launch the swarm — Peers start their autonomous loops
    async with nexus.swarm(researcher, writer, reviewer, db_path=":memory:") as cluster:
        print(f"🐝 Swarm is live with {cluster.peer_count} peers\n")

        # Submit a task — it gets published to Space, Peers self-organize
        result = await cluster.submit(
            "Write a short paragraph about decentralized AI agent systems",
            timeout=60.0,
        )
        print(f"📝 Result:\n{result}\n")

        # Submit another task — the swarm uses traces from the first task
        result2 = await cluster.submit(
            "Summarize the key benefits of multi-agent collaboration",
            timeout=60.0,
        )
        print(f"📝 Result 2:\n{result2}\n")

        print("🎉 Demo complete!")


if __name__ == "__main__":
    asyncio.run(main())
