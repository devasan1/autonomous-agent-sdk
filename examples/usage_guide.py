"""
Nexus 2.0 — 完整使用指南（可直接运行）

展示四种核心用法：
  1. 最简用法 — 3 行代码启动集群
  2. 带工具的 Peer — 让 Agent 能搜索、计算
  3. 任务链 — 多 Peer 协作完成复杂流程
  4. 群体智能 — 系统越用越聪明

运行前设置 API Key:
    export OPENAI_API_KEY=sk-...
    # 或
    export ANTHROPIC_API_KEY=sk-ant-...

    python examples/usage_guide.py
"""

import asyncio
import nexus


# ============================================================================
# 工具定义 — 普通 Python 函数，Peer 会自动发现参数类型
# ============================================================================

def web_search(query: str) -> str:
    """搜索网络获取最新信息"""
    # 实际项目中接入真实搜索 API（Tavily / SerpAPI / Bing）
    data = {
        "AI agents": "AI Agent 是能感知环境、自主决策、执行行动的智能系统。2025年多Agent协作成为主流范式。",
        "quantum computing": "量子计算利用量子叠加和纠缠实现并行计算，Google Willow芯片在2024年实现量子优越性。",
        "default": f"关于'{query}'的搜索结果：这是一个重要且快速发展的领域。",
    }
    for key, value in data.items():
        if key in query.lower():
            return value
    return data["default"]


def calculator(expression: str) -> str:
    """计算数学表达式"""
    try:
        result = eval(expression, {"__builtins__": {}})
        return f"计算结果: {expression} = {result}"
    except Exception as e:
        return f"计算错误: {e}"


def summarize_text(text: str) -> str:
    """对长文本进行摘要"""
    if len(text) > 200:
        return text[:200] + "... (已截断)"
    return text


# ============================================================================
# 示例 1：最简用法 — 3 个 Peer + 1 行 submit
# ============================================================================

async def example_1_basic():
    """
    最简单的用法：定义 Peer → 启动集群 → 提交任务

    底层发生了什么：
    1. submit() 将任务发布为 Artifact 到 Space
    2. 三个 Peer 的自治循环同时在扫描 Space
    3. 能力最匹配的 Peer 通过 CAS 原子操作抢到任务
    4. 该 Peer 执行 ReAct 循环 (Think→Act→Observe→Answer)
    5. 结果作为 Result Artifact 发布回 Space
    6. submit() 轮询到结果并返回
    """
    print("=" * 60)
    print("示例 1: 最简用法")
    print("=" * 60)

    # 定义 Peer — 每个都是自治节点
    researcher = nexus.Peer(
        "researcher",
        instructions="你是研究专家，擅长信息收集和分析。用中文回答。",
        capabilities=nexus.Capabilities(research=0.9, reasoning=0.8),
    )
    writer = nexus.Peer(
        "writer",
        instructions="你是写作专家，擅长创作清晰优美的内容。用中文回答。",
        capabilities=nexus.Capabilities(writing=0.9, creativity=0.8),
    )
    reviewer = nexus.Peer(
        "reviewer",
        instructions="你是审核专家，评估内容质量并提供改进建议。用中文回答。",
        capabilities=nexus.Capabilities(reasoning=0.9, writing=0.7),
    )

    # 启动集群并提交任务
    # model= 指定所有 Peer 默认使用的 LLM
    async with nexus.swarm(researcher, writer, reviewer, model="gpt-4o", db_path=":memory:") as cluster:
        result = await cluster.submit(
            "用一段话解释什么是去中心化AI Agent系统",
            timeout=30.0,
        )
        print(f"\n结果:\n{result}\n")


# ============================================================================
# 示例 2：带工具的 Peer
# ============================================================================

async def example_2_tools():
    """
    Peer 可以使用工具 — 就像给它装上了手和脚。

    工具是普通 Python 函数，Nexus 自动：
    - 从函数签名提取参数 JSON Schema
    - 转换为 OpenAI function calling 格式
    - 在 ReAct 循环中 LLM 决定何时调用哪个工具
    """
    print("=" * 60)
    print("示例 2: 带工具的 Peer")
    print("=" * 60)

    # 研究员有搜索能力
    researcher = nexus.Peer(
        "researcher",
        instructions="你是研究员。使用 web_search 工具搜索信息，然后综合分析。用中文回答。",
        capabilities=nexus.Capabilities(research=0.9),
        tools=[web_search],  # 直接传入函数！
    )

    # 分析师有计算能力
    analyst = nexus.Peer(
        "analyst",
        instructions="你是数据分析师。使用 calculator 计算，用 summarize_text 处理长文本。用中文回答。",
        capabilities=nexus.Capabilities(data_analysis=0.9, math=0.8),
        tools=[calculator, summarize_text],
    )

    async with nexus.swarm(researcher, analyst, model="gpt-4o", db_path=":memory:") as cluster:
        result = await cluster.submit(
            "搜索AI agents的最新进展，并计算如果每个agent每秒处理3个请求，10个agent一小时能处理多少请求",
            timeout=30.0,
        )
        print(f"\n结果:\n{result}\n")


# ============================================================================
# 示例 3：混合模型 — 每个 Peer 用不同的 LLM
# ============================================================================

async def example_3_mixed_models():
    """
    不同的 Peer 可以使用不同的 LLM！

    这是去中心化的天然优势：
    - 便宜的模型做简单任务
    - 强模型做复杂推理
    - 本地模型做敏感数据处理
    """
    print("=" * 60)
    print("示例 3: 混合模型")
    print("=" * 60)

    # 每个 Peer 指定自己的模型
    fast_worker = nexus.Peer(
        "fast_worker",
        instructions="你是快速执行者，简洁高效地完成任务。用中文回答。",
        capabilities=nexus.Capabilities(writing=0.7),
        model="gpt-4o-mini",  # 便宜快速
    )

    deep_thinker = nexus.Peer(
        "deep_thinker",
        instructions="你是深度思考者，善于复杂推理和分析。用中文回答。",
        capabilities=nexus.Capabilities(reasoning=0.95, research=0.9),
        model="gpt-4o",  # 强模型
    )

    # model= 是没指定模型的 Peer 的默认值
    async with nexus.swarm(fast_worker, deep_thinker, model="gpt-4o-mini", db_path=":memory:") as cluster:
        result = await cluster.submit(
            "深入分析去中心化系统相比中心化系统的三个核心优势",
            timeout=30.0,
        )
        print(f"\n结果:\n{result}\n")


# ============================================================================
# 示例 4：底层 API — 直接操作 Space
# ============================================================================

async def example_4_low_level():
    """
    你也可以跳过 Swarm，直接使用底层 API。

    这对于：
    - 自定义编排逻辑
    - 调试和测试
    - 理解系统内部工作原理
    特别有用。
    """
    print("=" * 60)
    print("示例 4: 底层 API — 直接操作 Space 和 Artifact")
    print("=" * 60)

    # 创建 Space（内存模式）
    space = nexus.SQLiteSpace(":memory:")

    # 手动发布任务 Artifact
    task = nexus.task_artifact(
        "写一首关于AI的诗",
        tags=["write", "creativity"],
        created_by="user",
        required_capabilities=nexus.Capabilities(writing=0.8, creativity=0.9),
    )
    await space.publish(task)
    print(f"✅ 发布任务: {task.id}")

    # 扫描 Space — 就像 Peer 的 sense 阶段
    open_tasks = await space.scan(nexus.ArtifactFilter(
        types=[nexus.ArtifactType.TASK],
        statuses=[nexus.ArtifactStatus.OPEN],
    ))
    print(f"✅ 扫描到 {len(open_tasks)} 个待认领任务")

    # 认领任务 — 原子 CAS 操作
    won = await space.claim(task.id, "peer_poet")
    print(f"✅ 认领结果: {'成功' if won else '失败（被别人抢了）'}")

    # 第二次认领同一任务 — 必然失败
    lost = await space.claim(task.id, "peer_other")
    print(f"✅ 重复认领: {'成功' if lost else '失败（已被认领）'}")

    # 发布结果
    result = nexus.result_artifact(
        parent_id=task.id,
        content_text="数据之河奔涌不息，\n神经网络编织梦想，\n硅基生命初绽光芒。",
        created_by="peer_poet",
        quality_score=0.88,
    )
    await space.publish(result)
    print(f"✅ 发布结果: {result.content['text']}")

    # 发布执行痕迹（Trace）— 为群体智能积累经验
    trace = nexus.trace_artifact(
        parent_id=task.id,
        created_by="peer_poet",
        task_pattern="写诗",
        strategy=["理解主题", "选择意象", "构建韵律", "打磨文字"],
        tools_used=[],
        quality_score=0.88,
        latency_seconds=3.2,
    )
    await space.publish(trace)
    print(f"✅ 记录执行痕迹（供后续 Peer 学习）")

    # 查询知识金字塔
    traces = await space.scan(nexus.ArtifactFilter(types=[nexus.ArtifactType.TRACE]))
    print(f"\n📊 知识金字塔:")
    print(f"   Traces: {len(traces)} 条经验记录")

    print()


# ============================================================================
# 示例 5：CRDT 和 EigenTrust — 分布式状态和信任
# ============================================================================

async def example_5_crdt_and_trust():
    """
    展示去中心化基础设施：
    - CRDT: 无冲突分布式数据结构
    - EigenTrust: 去中心化声誉系统
    """
    print("=" * 60)
    print("示例 5: CRDT 和 EigenTrust")
    print("=" * 60)

    # --- GCounter: 多节点计数 ---
    from nexus import GCounter
    node_a = GCounter()
    node_b = GCounter()

    # 每个节点各自增长
    node_a.increment("peer_a", 100)  # Peer A 用了 100 token
    node_b.increment("peer_b", 250)  # Peer B 用了 250 token

    # 无冲突合并
    merged = node_a.merge(node_b)
    print(f"✅ GCounter: Peer A={100}, Peer B={250}, 合并后总计={merged.value}")

    # --- ORSet: 成员管理 ---
    from nexus import ORSet
    members = ORSet()
    members.add("researcher", "node1")
    members.add("writer", "node1")
    members.add("reviewer", "node2")
    print(f"✅ ORSet: 活跃成员 = {members.elements}")

    members.remove("writer")  # writer 下线
    print(f"✅ ORSet: writer 离开后 = {members.elements}")

    # --- EigenTrust: 去中心化声誉 ---
    from nexus import EigenTrust
    from nexus.intelligence.eigentrust import TrustRecord

    trust = EigenTrust()
    # A 认为 B 很好(0.9)，C 一般(0.4)
    trust.record(TrustRecord(from_peer="A", to_peer="B", score=0.9))
    trust.record(TrustRecord(from_peer="A", to_peer="C", score=0.4))
    # B 认为 C 很好(0.8)
    trust.record(TrustRecord(from_peer="B", to_peer="C", score=0.8))
    # C 认为 B 还行(0.6)
    trust.record(TrustRecord(from_peer="C", to_peer="B", score=0.6))

    ranking = trust.get_ranking()
    print(f"✅ EigenTrust 声誉排名:")
    for peer_id, score in ranking:
        bar = "█" * int(score * 30)
        print(f"   {peer_id}: {score:.3f} {bar}")

    print()


# ============================================================================
# 主函数 — 选择要运行的示例
# ============================================================================

async def main():
    print()
    print("🐝 Nexus 2.0 — 去中心化 Agent 集群")
    print("=" * 60)
    print()

    # 不需要 API Key 的示例（纯本地逻辑）
    await example_4_low_level()
    await example_5_crdt_and_trust()

    # 需要 API Key 的示例（取消注释来运行）
    # await example_1_basic()
    # await example_2_tools()
    # await example_3_mixed_models()

    print("🎉 完成！")


if __name__ == "__main__":
    asyncio.run(main())
