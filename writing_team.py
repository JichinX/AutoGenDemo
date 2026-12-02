from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from autogen_agentchat.agents import AssistantAgent, BaseChatAgent
from autogen_agentchat.base import Response, TaskResult
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.messages import (
    BaseAgentEvent,
    BaseChatMessage,
    MemoryQueryEvent,
    StructuredMessage,
    TextMessage,
    ToolCallExecutionEvent,
    ToolCallRequestEvent,
)
from autogen_agentchat.teams import DiGraphBuilder, GraphFlow
from autogen_core import CancellationToken
from autogen_core.models import (
    ChatCompletionClient,
    CreateResult,
    LLMMessage,
    ModelCapabilities,
    ModelInfo,
    RequestUsage,
    UserMessage,
)
from autogen_core.memory import ListMemory, MemoryContent, MemoryMimeType
from autogen_core.tools import Tool, ToolSchema
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv
from pydantic import BaseModel

from knowledge import build_knowledge_tools, build_reference_memory, KnowledgeBase
from writing_models import (
    AgentTurn,
    ArticleOutline,
    ReferenceSource,
    ReviewDecision,
    WritingBrief,
    WritingResult,
)

load_dotenv()

DONE_MARKER = "[[WRITING_DONE]]"
REVIEWER_NAME = "reviewer_agent"

AGENT_LABELS = {
    "user": "用户任务",
    "outline_agent": "内容策划",
    "writer_agent": "撰写编辑",
    "editor_agent": "文字编辑",
    "reviewer_agent": "质量审稿",
    "finalizer_agent": "成稿输出",
}

DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MAX_TOKENS = 8_192
LENGTH_LOWER_RATIO = 0.85
LENGTH_UPPER_RATIO = 1.15
MAX_STAGE_ATTEMPTS = 3


class ConfigurationError(RuntimeError):
    """模型配置缺失或无效。"""


@dataclass(frozen=True)
class OutlineStageOutput:
    outline: ArticleOutline
    turn: AgentTurn
    agent_state: dict[str, Any]


@dataclass(frozen=True)
class GraphStageOutput:
    result: WritingResult
    team_state: dict[str, Any]


WorkflowEventCallback = Callable[[str, str, dict[str, object]], Awaitable[None]]


class FinalizerAgent(BaseChatAgent):
    """GraphFlow 的末端节点，将结构化审稿结果转换为最终文章。"""

    def __init__(self) -> None:
        super().__init__(
            name="finalizer_agent",
            description="接收已通过的审稿结果并输出最终 Markdown 文章。",
        )

    @property
    def produced_message_types(self) -> list[type[BaseChatMessage]]:
        return [TextMessage]

    async def on_messages(
        self,
        messages: Sequence[BaseChatMessage],
        cancellation_token: CancellationToken,
    ) -> Response:
        for message in reversed(messages):
            if (
                isinstance(message, StructuredMessage)
                and isinstance(message.content, ReviewDecision)
            ):
                return Response(
                    chat_message=TextMessage(
                        content=message.content.final_article.strip(),
                        source=self.name,
                    )
                )
        raise ValueError("FinalizerAgent 未收到结构化 ReviewDecision")

    async def on_reset(self, cancellation_token: CancellationToken) -> None:
        return None


class RetryingChatCompletionClient(ChatCompletionClient):
    """对空模型响应进行有限重试，避免 GraphFlow 节点无输出后停滞。"""

    def __init__(self, delegate: ChatCompletionClient, max_attempts: int = 3) -> None:
        self._delegate = delegate
        self._max_attempts = max_attempts

    async def create(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema] = [],
        tool_choice: Tool | str = "auto",
        json_output: bool | type[BaseModel] | None = None,
        extra_create_args: dict[str, object] | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> CreateResult:
        current_messages = list(messages)
        last_result: CreateResult | None = None
        for attempt in range(self._max_attempts):
            last_result = await self._delegate.create(
                current_messages,
                tools=tools,
                tool_choice=tool_choice,
                json_output=json_output,
                extra_create_args=extra_create_args or {},
                cancellation_token=cancellation_token,
            )
            if not isinstance(last_result.content, str) or last_result.content.strip():
                return last_result
            if attempt + 1 < self._max_attempts:
                retry_messages = list(current_messages)
                if retry_messages and isinstance(retry_messages[-1], UserMessage):
                    last = retry_messages[-1]
                    if isinstance(last.content, str):
                        retry_messages[-1] = UserMessage(
                            content=(
                                f"{last.content}\n\n上一次响应为空。"
                                "请直接输出要求的最终内容，不要只输出推理过程。"
                            ),
                            source=last.source,
                        )
                current_messages = retry_messages
        if last_result is None:
            raise RuntimeError("模型没有返回任何结果")
        return last_result

    def create_stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema] = [],
        tool_choice: Tool | str = "auto",
        json_output: bool | type[BaseModel] | None = None,
        extra_create_args: dict[str, object] | None = None,
        cancellation_token: CancellationToken | None = None,
    ):
        return self._delegate.create_stream(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            json_output=json_output,
            extra_create_args=extra_create_args or {},
            cancellation_token=cancellation_token,
        )

    async def close(self) -> None:
        await self._delegate.close()

    def actual_usage(self) -> RequestUsage:
        return self._delegate.actual_usage()

    def total_usage(self) -> RequestUsage:
        return self._delegate.total_usage()

    def count_tokens(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema] = [],
    ) -> int:
        return self._delegate.count_tokens(messages, tools=tools)

    def remaining_tokens(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema] = [],
    ) -> int:
        return self._delegate.remaining_tokens(messages, tools=tools)

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._delegate.capabilities

    @property
    def model_info(self) -> ModelInfo:
        return self._delegate.model_info


def get_model_name() -> str:
    return os.getenv("AUTOGEN_MODEL") or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL


def get_base_url() -> str:
    return (
        os.getenv("AUTOGEN_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or DEFAULT_BASE_URL
    )


def get_max_tokens() -> int:
    value = os.getenv("AUTOGEN_MAX_TOKENS")
    if value is None:
        return DEFAULT_MAX_TOKENS
    try:
        return max(512, min(int(value), 32_768))
    except ValueError as exc:
        raise ConfigurationError("AUTOGEN_MAX_TOKENS 必须是整数。") from exc


def _read_api_key() -> str | None:
    configured_path = os.getenv("AUTOGEN_API_KEY_FILE") or os.getenv(
        "DEEPSEEK_API_KEY_FILE"
    )
    candidates = [Path(configured_path)] if configured_path else []
    candidates.append(Path("deepseek_api_key"))

    for path in candidates:
        if path.is_file():
            value = path.read_text(encoding="utf-8").strip()
            if value:
                return value

    for name in (
        "AUTOGEN_API_KEY",
        "DEEPSEEK_API_KEY",
        "deepseek_api_key",
        "OPENAI_API_KEY",
    ):
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()
    return None


def create_model_client() -> OpenAIChatCompletionClient:
    """创建支持 OpenAI 及 OpenAI 兼容接口的模型客户端。"""

    model = get_model_name()
    api_key = _read_api_key()
    base_url = get_base_url()

    if not api_key:
        raise ConfigurationError(
            "缺少模型密钥。请设置 DEEPSEEK_API_KEY、AUTOGEN_API_KEY，"
            "或将密钥写入项目根目录的 deepseek_api_key 文件。"
        )

    # 显式声明能力，兼容 OpenAI、DeepSeek、Ollama 等 OpenAI 格式服务。
    model_info = {
        "vision": False,
        "function_calling": True,
        "json_output": True,
        "family": "unknown",
        "structured_output": True,
        "multiple_system_messages": True,
    }

    kwargs: dict[str, object] = {
        "model": model,
        "api_key": api_key,
        "max_tokens": get_max_tokens(),
        "model_info": model_info,
    }
    if base_url:
        kwargs["base_url"] = base_url

    return OpenAIChatCompletionClient(**kwargs)


def _length_bounds(brief: WritingBrief) -> tuple[int, int]:
    return (
        int(brief.word_count * LENGTH_LOWER_RATIO),
        int(brief.word_count * LENGTH_UPPER_RATIO),
    )


def _article_length(text: str) -> int:
    return len(text.strip())


def _length_feedback(text: str, brief: WritingBrief) -> str:
    actual = _article_length(text)
    lower, upper = _length_bounds(brief)
    if actual < lower:
        return (
            f"当前稿按 Python len() 计算为 {actual} 字符，低于允许范围 "
            f"{lower}-{upper}。请补足核心论证和必要解释，但不得添加未经核实的事实。"
        )
    if actual > upper:
        return (
            f"当前稿按 Python len() 计算为 {actual} 字符，超过允许范围 "
            f"{lower}-{upper}。请删除重复、泛化建议和次要例子，保留全部硬性要求。"
        )
    return f"当前稿按 Python len() 计算为 {actual} 字符，符合范围 {lower}-{upper}。"


def _has_unresolved_placeholders(text: str, brief: WritingBrief) -> bool:
    placeholder = "[待核验]"
    placeholder_allowed = any("待核验" in item for item in brief.requirements)
    return not placeholder_allowed and placeholder in text


def _build_task(brief: WritingBrief) -> str:
    lower, upper = _length_bounds(brief)
    requirements = (
        "\n".join(f"- {item}" for item in brief.requirements)
        if brief.requirements
        else "- 暂无额外要求"
    )
    return f"""请完成以下写作任务：

主题：{brief.topic}
目标读者：{brief.audience}
写作风格：{brief.style}
目标字数：{brief.word_count} 字
硬性长度范围：最终 Markdown 文本按 Python len() 计算必须在 {lower}-{upper} 字符之间
优化目标：尽量靠近 {brief.word_count} 字符，不要把允许范围的下限当作目标
附加要求：
{requirements}

硬性约束：
1. 最终稿不得超出 {lower}-{upper} 字符范围。宁删不扩；篇幅超限时先压缩重复内容。
2. 最终稿件使用 Markdown，必须完整、可直接发布。
3. 不得编造数据、人物经历、研究结论或引用来源。优先删除或稳妥改写无法确认的信息；除非用户明确要求，终稿不得保留“[待核验]”等占位符。
4. 不要讨论协作过程，最终交付只包含文章内容。
"""


def _make_outline_agent(
    model_client: ChatCompletionClient,
    *,
    memory: list[ListMemory] | None = None,
) -> AssistantAgent:
    return AssistantAgent(
        name="outline_agent",
        model_client=model_client,
        memory=memory,
        output_content_type=ArticleOutline,
        description="负责分析写作需求并制定文章大纲。",
        system_message="""你是资深内容策划。
根据写作任务输出一份可执行的写作大纲，必须包含：
- 核心论点与目标读者
- 标题建议（2 个）
- 文章结构、各部分要点和字数预算
- 各章节 target_chars 的总和必须落在任务给定的硬性长度范围内
- 可能的逻辑风险或待核验事项

此阶段只输出大纲，不写正文。不要编造事实、数据或引用。""",
    )


def _make_writer_agent(
    model_client: ChatCompletionClient,
    *,
    tools: list[object] | None = None,
    memory: list[ListMemory] | None = None,
) -> AssistantAgent:
    return AssistantAgent(
        name="writer_agent",
        model_client=model_client,
        tools=tools,
        memory=memory,
        reflect_on_tool_use=True,
        max_tool_iterations=2,
        description="负责依据大纲完成文章初稿。",
        system_message="""你是中文文章撰写者。
根据用户任务和最新的策划大纲，写出一篇完整、连贯、符合目标字数的 Markdown 文章。
要求：
- 直接输出文章正文，不要写“好的”“以下是初稿”等过程性话语
- 严格覆盖大纲要点，并回应全部附加要求
- 必须主动控制长度，不能因为解释充分而突破任务给定的硬性范围
- 每个主要章节使用完整段落说明“为什么、怎么做、边界是什么”，不能只罗列短句或写成提纲
- 涉及用户参考资料中的事实时，可使用 search_knowledge 和 read_knowledge_source 工具
- 使用具体、准确的表达；不得编造数据、案例、研究和引用
- 对无法确认的信息优先删除或改写为稳妥表述，不要把占位符留进终稿

如果已有编辑或审稿反馈，请优先逐项修正。""",
    )


def _make_editor_agent(
    model_client: ChatCompletionClient,
    *,
    tools: list[object] | None = None,
    memory: list[ListMemory] | None = None,
) -> AssistantAgent:
    return AssistantAgent(
        name="editor_agent",
        model_client=model_client,
        tools=tools,
        memory=memory,
        reflect_on_tool_use=True,
        max_tool_iterations=2,
        description="负责结构、逻辑、事实风险和语言质量编辑。",
        system_message="""你是严谨的文字编辑。
基于输入稿件完成编辑并直接输出完整的 Markdown 终稿。
检查以下方面：
- 结构是否完整，段落是否从问题自然推进到结论
- 论点是否有足够解释，是否存在逻辑跳跃或重复
- 是否存在未经证实的数据、引文或绝对化表述
- 语言是否清楚、简洁，是否符合目标读者和写作风格
- 标题与正文是否一致，文本长度是否严格落在给定范围

如果输入稿超长，必须优先删除重复、空泛铺垫和次要例子，不要继续扩写。
如果输入稿过短，只补充必要解释，并保留全部硬性要求。
- 压缩后仍须是可发布文章，不能变成只有标题和短句的提纲；每个主要章节保留完整解释和可执行细节
- 删除“[待核验]”等占位符，或改写成不依赖未核实事实的稳妥表述
- 对数字、人物、研究和引文使用 find_claim_evidence 核查；没有证据时改写或删除
不要只列出修改建议，也不要写编辑说明。不得擅自添加未经核实的“事实”来补足内容。""",
    )


def _make_reviewer_agent(
    model_client: ChatCompletionClient,
    *,
    tools: list[object] | None = None,
    memory: list[ListMemory] | None = None,
) -> AssistantAgent:
    return AssistantAgent(
        name=REVIEWER_NAME,
        model_client=model_client,
        tools=tools,
        memory=memory,
        output_content_type=ReviewDecision,
        description="负责质量验收并输出最终成稿。",
        system_message=f"""你是最终质量审稿人。
先按 Python len() 估算文本长度，再逐项检查用户要求、结构、逻辑、表达和事实安全。
对数字、人物、研究、引文和明确事实判断使用 find_claim_evidence 工具核查；
没有参考资料证据时，不得声称已经完成外部事实核验。

如果文本长度不在任务给定范围内：
- 以“需要返工”开头
- 第一条明确写出“篇幅：当前约 X 字符，要求 A-B 字符”
- 给出压缩或扩写策略
- 不要输出完成标记

如果文本长度合格但其他质量尚未达标：
- 以“需要返工”开头
- 只列出明确、可执行的修改项
- 不要输出完成标记

以下情况即使长度合格也必须返工：
- 正文主要由短句罗列构成，缺少完整解释或执行细节，更像提纲
- 用户未明确要求，终稿仍残留“[待核验]”等占位符

如果长度和质量均达标：
- 在不扩大篇幅的前提下做最后润色
- 在 final_article 中返回完整 Markdown 文章
- approved 设为 true，issues 和 revision_instructions 留空
""",
    )


def _outline_prompt(brief: WritingBrief) -> str:
    return f"""{_build_task(brief)}

当前阶段：内容策划。
只输出大纲，不写文章。大纲中各章节字数预算之和必须落在硬性长度范围内。"""


def _writer_prompt(brief: WritingBrief, outline: str) -> str:
    return f"""{_build_task(brief)}

最新策划大纲：
```markdown
{outline}
```

当前阶段：撰写初稿。
只输出完整 Markdown 文章。按大纲写作，并把最终文本控制在硬性长度范围内。"""


def _editor_prompt(
    brief: WritingBrief,
    draft: str,
    *,
    feedback: str = "",
) -> str:
    feedback_section = (
        f"\n必须优先处理的反馈：\n{feedback}\n" if feedback else ""
    )
    return f"""{_build_task(brief)}

待编辑稿件：
```markdown
{draft}
```
{feedback_section}
当前阶段：文字编辑。
直接输出完整 Markdown 终稿，不要输出编辑说明。必须把最终文本控制在硬性长度范围内。"""


def _reviewer_prompt(brief: WritingBrief, article: str) -> str:
    lower, upper = _length_bounds(brief)
    return f"""{_build_task(brief)}

待审稿件：
```markdown
{article}
```

当前阶段：最终审稿。
允许长度范围为 {lower}-{upper} 字符。任何超限都必须返工，不能输出完成标记。
如已达标，输出最终文章并在末尾另起一行写 {DONE_MARKER}。"""


def _turn_from_message(message: TextMessage) -> AgentTurn:
    usage = message.models_usage
    return AgentTurn(
        agent=AGENT_LABELS.get(message.source, message.source),
        content=message.content.replace(DONE_MARKER, "").strip(),
        prompt_tokens=usage.prompt_tokens if usage is not None else 0,
        completion_tokens=usage.completion_tokens if usage is not None else 0,
    )


def _best_article(articles: list[str], target: int) -> str:
    if not articles:
        raise RuntimeError("写作团队没有产生可用稿件。")
    return min(articles, key=lambda article: abs(_article_length(article) - target))


def _structured_turn(message: StructuredMessage[BaseModel]) -> AgentTurn:
    usage = message.models_usage
    return AgentTurn(
        agent=AGENT_LABELS.get(message.source, message.source),
        content=message.content.model_dump_json(indent=2),
        prompt_tokens=usage.prompt_tokens if usage is not None else 0,
        completion_tokens=usage.completion_tokens if usage is not None else 0,
    )


def _graph_message_turn(message: BaseChatMessage) -> AgentTurn | None:
    if isinstance(message, StructuredMessage):
        return _structured_turn(message)
    if isinstance(message, TextMessage):
        content = message.content.replace(DONE_MARKER, "").strip()
        if not content:
            return None
        return _turn_from_message(message)
    return None


def _stage_for_source(source: str) -> str:
    return {
        "outline_agent": "outline",
        "writer_agent": "writing",
        "editor_agent": "editing",
        "reviewer_agent": "review",
        "finalizer_agent": "finalizing",
        "user": "input",
    }.get(source, "workflow")


def _event_value_dump(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump()
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return value
    return str(value)


async def _emit_stream_event(
    callback: WorkflowEventCallback | None,
    event_type: str,
    message: str,
    data: dict[str, object],
) -> None:
    if callback is not None:
        await callback(event_type, message, data)


async def _emit_agent_stream_item(
    item: BaseAgentEvent | BaseChatMessage,
    callback: WorkflowEventCallback | None,
) -> None:
    if isinstance(item, MemoryQueryEvent):
        await _emit_stream_event(
            callback,
            "tool_event",
            "智能体已查询参考资料记忆",
            {
                "agent": AGENT_LABELS.get(item.source, item.source),
                "stage": _stage_for_source(item.source),
                "phase": "memory",
                "results": [
                    {
                        "metadata": content.metadata or {},
                        "mime_type": str(content.mime_type),
                    }
                    for content in item.content
                ],
            },
        )
        return
    if isinstance(item, ToolCallRequestEvent):
        await _emit_stream_event(
            callback,
            "tool_event",
            "智能体正在调用工具",
            {
                "agent": AGENT_LABELS.get(item.source, item.source),
                "stage": _stage_for_source(item.source),
                "phase": "request",
                "calls": [_event_value_dump(call) for call in item.content],
            },
        )
        return
    if isinstance(item, ToolCallExecutionEvent):
        await _emit_stream_event(
            callback,
            "tool_event",
            "工具返回结果",
            {
                "agent": AGENT_LABELS.get(item.source, item.source),
                "stage": _stage_for_source(item.source),
                "phase": "result",
                "results": [_event_value_dump(result) for result in item.content],
            },
        )
        return
    if isinstance(item, (TextMessage, StructuredMessage)):
        turn = _graph_message_turn(item)
        if turn is None:
            return
        await _emit_stream_event(
            callback,
            "agent_message",
            f"{turn.agent}完成一次输出",
            {
                "agent": turn.agent,
                "stage": _stage_for_source(item.source),
                "content": turn.content,
                "prompt_tokens": turn.prompt_tokens,
                "completion_tokens": turn.completion_tokens,
            },
        )


def build_writing_graph(
    model_client: ChatCompletionClient,
    brief: WritingBrief,
    *,
    tools: list[object] | None = None,
    memory: list[ListMemory] | None = None,
) -> GraphFlow:
    """创建“撰写 → 编辑 → 审稿 → 条件返工”的 AutoGen GraphFlow。"""

    writer = _make_writer_agent(model_client, tools=tools, memory=memory)
    editor = _make_editor_agent(model_client, tools=tools, memory=memory)
    # 结构化输出会走 OpenAI SDK 的自动解析路径，普通函数工具不是 strict schema。
    # 工具检索由撰写和编辑节点完成，审稿节点通过共享记忆读取相同参考资料。
    reviewer = _make_reviewer_agent(model_client, memory=memory)
    finalizer = FinalizerAgent()
    lower, upper = _length_bounds(brief)

    def needs_revision(message: BaseChatMessage) -> bool:
        if not isinstance(message, StructuredMessage):
            return False
        decision = message.content
        if not isinstance(decision, ReviewDecision):
            return False
        article = decision.final_article.strip()
        return (
            not decision.approved
            or not article
            or not lower <= _article_length(article) <= upper
            or _has_unresolved_placeholders(article, brief)
        )

    def is_approved(message: BaseChatMessage) -> bool:
        return (
            isinstance(message, StructuredMessage)
            and isinstance(message.content, ReviewDecision)
            and not needs_revision(message)
        )

    builder = DiGraphBuilder()
    builder.add_node(writer)
    builder.add_node(editor)
    builder.add_node(reviewer)
    builder.add_node(finalizer)
    builder.add_edge(writer, editor)
    builder.add_edge(editor, reviewer)
    builder.add_edge(reviewer, finalizer, condition=is_approved)
    builder.add_edge(
        reviewer,
        editor,
        condition=needs_revision,
        activation_group="revision_loop",
        activation_condition="any",
    )
    builder.set_entry_point(writer)
    graph = builder.build()

    return GraphFlow(
        [writer, editor, reviewer, finalizer],
        graph,
        max_turns=9,
        termination_condition=MaxMessageTermination(max_messages=10),
        custom_message_types=[StructuredMessage[ReviewDecision]],
    )


async def run_outline_with_stream(
    brief: WritingBrief,
    model_client: ChatCompletionClient,
    *,
    memory: list[ListMemory] | None = None,
    feedback: str = "",
    on_event: WorkflowEventCallback | None = None,
) -> OutlineStageOutput:
    """流式运行结构化大纲节点，并保存 Agent 状态。"""

    last_error: Exception | None = None
    prompt = _outline_prompt(brief)
    if feedback:
        prompt += f"\n\n用户对上一版大纲的修改意见：\n{feedback}"

    for _ in range(MAX_STAGE_ATTEMPTS):
        agent = _make_outline_agent(model_client, memory=memory)
        result: TaskResult | None = None
        try:
            async for item in agent.run_stream(task=prompt):
                if isinstance(item, TaskResult):
                    result = item
                else:
                    await _emit_agent_stream_item(item, on_event)
        except Exception as exc:
            last_error = exc
            continue
        if result is None:
            last_error = RuntimeError("内容策划没有返回 TaskResult")
            continue
        messages = [
            message
            for message in result.messages
            if isinstance(message, StructuredMessage)
            and message.source == "outline_agent"
            and isinstance(message.content, ArticleOutline)
        ]
        if not messages:
            last_error = RuntimeError("内容策划没有返回结构化大纲")
            continue
        state = dict(await agent.save_state())
        return OutlineStageOutput(
            outline=messages[-1].content,
            turn=_structured_turn(messages[-1]),
            agent_state=state,
        )
    raise RuntimeError(f"内容策划连续失败：{last_error}")


def _graph_task(brief: WritingBrief, outline: ArticleOutline) -> str:
    return f"""{_writer_prompt(brief, outline.model_dump_json(indent=2))}

GraphFlow 要求：
1. 当前从撰写节点开始。
2. 编辑节点输出完整 Markdown 终稿。
3. 审稿节点输出结构化 ReviewDecision。
4. approved=false 时通过条件边回到编辑节点；approved=true 时结束。"""


def _collect_graph_turns(
    messages: list[BaseChatMessage],
    *,
    initial_turns: list[AgentTurn],
) -> list[AgentTurn]:
    turns = [*initial_turns]
    for message in messages:
        turn = _graph_message_turn(message)
        if turn is not None:
            turns.append(turn)
    return turns


def _result_from_graph_messages(
    *,
    brief: WritingBrief,
    outline: ArticleOutline,
    graph_result: TaskResult,
    initial_turns: list[AgentTurn],
    started_at: float,
) -> WritingResult:
    lower, upper = _length_bounds(brief)
    messages = [
        message
        for message in graph_result.messages
        if isinstance(message, BaseChatMessage)
    ]
    turns = _collect_graph_turns(messages, initial_turns=initial_turns)
    decisions = [
        message.content
        for message in messages
        if isinstance(message, StructuredMessage)
        and message.source == REVIEWER_NAME
        and isinstance(message.content, ReviewDecision)
    ]
    review = decisions[-1] if decisions else None
    articles = [
        turn.content
        for turn in turns
        if turn.agent in {"撰写编辑", "文字编辑"}
    ]
    if review is not None and review.final_article.strip():
        articles.append(review.final_article.strip())
    final_text = _best_article(articles, brief.word_count)
    approved = bool(
        review
        and review.approved
        and review.final_article.strip()
        and lower <= _article_length(review.final_article.strip()) <= upper
        and not _has_unresolved_placeholders(review.final_article, brief)
    )
    return WritingResult(
        final_text=review.final_article.strip() if approved and review else final_text,
        approved=approved,
        stop_reason=(
            graph_result.stop_reason
            or (
                "Structured review approved"
                if approved
                else "Graph ended without an approved structured review"
            )
        ),
        transcript=turns,
        model=get_model_name(),
        duration_seconds=perf_counter() - started_at,
        prompt_tokens=sum(turn.prompt_tokens for turn in turns),
        completion_tokens=sum(turn.completion_tokens for turn in turns),
        outline=outline,
        review=review,
    )


async def run_writing_graph_with_stream(
    brief: WritingBrief,
    outline: ArticleOutline,
    model_client: ChatCompletionClient,
    *,
    tools: list[object] | None = None,
    memory: list[ListMemory] | None = None,
    initial_turns: list[AgentTurn] | None = None,
    feedback: str = "",
    previous_article: str = "",
    started_at: float | None = None,
    on_event: WorkflowEventCallback | None = None,
) -> GraphStageOutput:
    """流式运行 GraphFlow，并保存 Team 状态。"""

    started_at = started_at if started_at is not None else perf_counter()
    task = _graph_task(brief, outline)
    if previous_article:
        task += f"\n\n上一版文章：\n```markdown\n{previous_article}\n```"
    if feedback:
        task += f"\n\n人工审阅反馈：\n{feedback}"

    graph = build_writing_graph(model_client, brief, tools=tools, memory=memory)
    result: TaskResult | None = None
    async for item in graph.run_stream(task=task):
        if isinstance(item, TaskResult):
            result = item
        else:
            await _emit_agent_stream_item(item, on_event)
    if result is None:
        raise RuntimeError("GraphFlow 没有返回 TaskResult")

    state = dict(await graph.save_state())
    writing_result = _result_from_graph_messages(
        brief=brief,
        outline=outline,
        graph_result=result,
        initial_turns=initial_turns or [],
        started_at=started_at,
    )
    return GraphStageOutput(result=writing_result, team_state=state)


async def run_writing_team(
    brief: WritingBrief,
    *,
    model_client: ChatCompletionClient | None = None,
) -> WritingResult:
    """使用结构化大纲和 GraphFlow 运行一次完整写作任务。"""

    owns_client = model_client is None
    base_client = model_client or create_model_client()
    client = RetryingChatCompletionClient(base_client)
    knowledge_base = KnowledgeBase.from_brief(brief)
    reference_memory = await build_reference_memory(knowledge_base)
    knowledge_tools = build_knowledge_tools(knowledge_base)
    started_at = perf_counter()
    try:
        outline_stage = await run_outline_with_stream(
            brief,
            client,
            memory=[reference_memory],
        )
        initial_turns = [
            AgentTurn(agent="用户任务", content=_build_task(brief)),
            outline_stage.turn,
        ]
        graph_stage = await run_writing_graph_with_stream(
            brief,
            outline_stage.outline,
            client,
            tools=knowledge_tools.all,
            memory=[reference_memory],
            initial_turns=initial_turns,
            started_at=started_at,
        )
        return graph_stage.result
    finally:
        if owns_client:
            await client.close()


def cli() -> None:
    parser = argparse.ArgumentParser(description="基于 AutoGen 的多智能体写作助手")
    parser.add_argument("topic", help="文章主题")
    parser.add_argument("--audience", default="普通读者", help="目标读者")
    parser.add_argument("--style", default="清晰、有逻辑、自然", help="写作风格")
    parser.add_argument("--words", type=int, default=1_200, help="目标字数")
    parser.add_argument(
        "--requirement",
        action="append",
        default=[],
        help="附加要求，可重复传入",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="同时打印各智能体的协作过程",
    )
    args = parser.parse_args()

    brief = WritingBrief(
        topic=args.topic,
        audience=args.audience,
        style=args.style,
        word_count=args.words,
        requirements=args.requirement,
    )

    try:
        result = asyncio.run(run_writing_team(brief))
    except ConfigurationError as exc:
        parser.error(str(exc))

    if args.verbose:
        for turn in result.transcript:
            print(f"\n===== {turn.agent} =====\n")
            print(turn.content)
    else:
        print(result.final_text)

    if not result.approved:
        print("\n[提示] 达到轮次上限或稿件未通过审稿，以上为当前最佳版本。")


if __name__ == "__main__":
    cli()
