from __future__ import annotations

import argparse
import asyncio
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import TextMessage
from autogen_core.models import ChatCompletionClient
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

DONE_MARKER = "[[WRITING_DONE]]"
REVIEWER_NAME = "reviewer_agent"

AGENT_LABELS = {
    "user": "用户任务",
    "outline_agent": "内容策划",
    "writer_agent": "撰写编辑",
    "editor_agent": "文字编辑",
    "reviewer_agent": "质量审稿",
}

DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MAX_TOKENS = 8_192
LENGTH_LOWER_RATIO = 0.85
LENGTH_UPPER_RATIO = 1.15
MAX_STAGE_ATTEMPTS = 3
MAX_REVIEW_ROUNDS = 2


class WritingBrief(BaseModel):
    """写作任务输入。"""

    topic: str = Field(min_length=2, max_length=2_000, description="文章主题")
    audience: str = Field(default="普通读者", max_length=200, description="目标读者")
    style: str = Field(
        default="清晰、有逻辑、自然",
        max_length=200,
        description="写作风格",
    )
    word_count: int = Field(default=1_200, ge=300, le=8_000, description="目标字数")
    requirements: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="附加要求，例如必须覆盖的观点",
    )


class AgentTurn(BaseModel):
    """一次智能体发言。"""

    agent: str
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class WritingResult(BaseModel):
    """多智能体写作结果。"""

    final_text: str
    approved: bool
    stop_reason: str | None
    transcript: list[AgentTurn]
    model: str = DEFAULT_MODEL
    duration_seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ConfigurationError(RuntimeError):
    """模型配置缺失或无效。"""


@dataclass(frozen=True)
class StageOutput:
    content: str
    turn: AgentTurn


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
        "function_calling": False,
        "json_output": False,
        "family": "unknown",
        "structured_output": False,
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


def _make_outline_agent(model_client: ChatCompletionClient) -> AssistantAgent:
    return AssistantAgent(
        name="outline_agent",
        model_client=model_client,
        description="负责分析写作需求并制定文章大纲。",
        system_message="""你是资深内容策划。
根据写作任务输出一份可执行的写作大纲，必须包含：
- 核心论点与目标读者
- 标题建议（2 个）
- 文章结构和各部分要点
- 各部分的字数预算，总和必须落在任务给定的硬性长度范围内
- 可能的逻辑风险或待核验事项

此阶段只输出大纲，不写正文。不要编造事实、数据或引用。""",
    )


def _make_writer_agent(model_client: ChatCompletionClient) -> AssistantAgent:
    return AssistantAgent(
        name="writer_agent",
        model_client=model_client,
        description="负责依据大纲完成文章初稿。",
        system_message="""你是中文文章撰写者。
根据用户任务和最新的策划大纲，写出一篇完整、连贯、符合目标字数的 Markdown 文章。
要求：
- 直接输出文章正文，不要写“好的”“以下是初稿”等过程性话语
- 严格覆盖大纲要点，并回应全部附加要求
- 必须主动控制长度，不能因为解释充分而突破任务给定的硬性范围
- 每个主要章节使用完整段落说明“为什么、怎么做、边界是什么”，不能只罗列短句或写成提纲
- 使用具体、准确的表达；不得编造数据、案例、研究和引用
- 对无法确认的信息优先删除或改写为稳妥表述，不要把占位符留进终稿

如果已有编辑或审稿反馈，请优先逐项修正。""",
    )


def _make_editor_agent(model_client: ChatCompletionClient) -> AssistantAgent:
    return AssistantAgent(
        name="editor_agent",
        model_client=model_client,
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
不要只列出修改建议，也不要写编辑说明。不得擅自添加未经核实的“事实”来补足内容。""",
    )


def _make_reviewer_agent(model_client: ChatCompletionClient) -> AssistantAgent:
    return AssistantAgent(
        name=REVIEWER_NAME,
        model_client=model_client,
        description="负责质量验收并输出最终成稿。",
        system_message=f"""你是最终质量审稿人。
先按 Python len() 估算文本长度，再逐项检查用户要求、结构、逻辑、表达和事实安全。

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
- 直接输出完整 Markdown 文章
- 文章末尾另起一行，只写 {DONE_MARKER}
- 不要在标记前后添加解释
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


def _editor_fallback_prompt(
    brief: WritingBrief,
    draft: str,
    *,
    feedback: str = "",
) -> str:
    lower, upper = _length_bounds(brief)
    requirements = "\n".join(f"- {item}" for item in brief.requirements)
    feedback_section = f"\n优先修改：{feedback}\n" if feedback else ""
    return f"""编辑下面的文章。只输出最终 Markdown 正文，不要分析、解释或复述要求。

必须满足：
- 全文 {lower}-{upper} 字符，尽量接近 {brief.word_count} 字符
- 每个主要章节使用完整段落，不能变成短句提纲
- 删除“[待核验]”占位符
{requirements}
{feedback_section}
文章：
{draft}"""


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


async def _run_agent_stage(
    factory: Callable[[], AssistantAgent],
    prompt: str,
    *,
    retry_prompt: str | None = None,
) -> StageOutput:
    errors: list[str] = []
    agent_name = factory().name
    for attempt in range(MAX_STAGE_ATTEMPTS):
        agent = factory()
        current_prompt = prompt if attempt == 0 else (retry_prompt or prompt)
        try:
            result = await agent.run(task=current_prompt)
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            continue

        messages = [
            message
            for message in result.messages
            if isinstance(message, TextMessage) and message.source == agent_name
        ]
        if not messages:
            errors.append("没有返回文本消息")
            continue

        content = messages[-1].content.strip()
        if not content:
            errors.append("返回了空文本")
            continue

        return StageOutput(content=content, turn=_turn_from_message(messages[-1]))

    raise RuntimeError(
        f"{AGENT_LABELS.get(agent_name, agent_name)}连续 {MAX_STAGE_ATTEMPTS} 次"
        f"未产生有效输出：{'；'.join(errors)}"
    )


def _best_article(articles: list[str], target: int) -> str:
    if not articles:
        raise RuntimeError("写作团队没有产生可用稿件。")
    return min(articles, key=lambda article: abs(_article_length(article) - target))


async def run_writing_team(
    brief: WritingBrief,
    *,
    model_client: ChatCompletionClient | None = None,
) -> WritingResult:
    """运行一次完整的多智能体写作流程。"""

    owns_client = model_client is None
    client = model_client or create_model_client()
    started_at = perf_counter()
    lower, upper = _length_bounds(brief)
    turns = [AgentTurn(agent="用户任务", content=_build_task(brief))]
    articles: list[str] = []
    try:
        outline = await _run_agent_stage(
            lambda: _make_outline_agent(client),
            _outline_prompt(brief),
        )
        turns.append(outline.turn)

        draft = await _run_agent_stage(
            lambda: _make_writer_agent(client),
            _writer_prompt(brief, outline.content),
        )
        turns.append(draft.turn)
        articles.append(draft.content)

        edited = await _run_agent_stage(
            lambda: _make_editor_agent(client),
            _editor_prompt(brief, draft.content),
            retry_prompt=_editor_fallback_prompt(brief, draft.content),
        )
        turns.append(edited.turn)
        articles.append(edited.content)

        if not lower <= _article_length(edited.content) <= upper:
            edited = await _run_agent_stage(
                lambda: _make_editor_agent(client),
                _editor_prompt(
                    brief,
                    edited.content,
                    feedback=_length_feedback(edited.content, brief),
                ),
                retry_prompt=_editor_fallback_prompt(
                    brief,
                    edited.content,
                    feedback=_length_feedback(edited.content, brief),
                ),
            )
            turns.append(edited.turn)
            articles.append(edited.content)

        review_feedback = ""
        for review_round in range(MAX_REVIEW_ROUNDS):
            review = await _run_agent_stage(
                lambda: _make_reviewer_agent(client),
                _reviewer_prompt(brief, edited.content),
            )
            turns.append(review.turn)

            candidate = review.content.replace(DONE_MARKER, "").strip()
            if DONE_MARKER in review.content:
                articles.append(candidate)
                if (
                    lower <= _article_length(candidate) <= upper
                    and not _has_unresolved_placeholders(candidate, brief)
                ):
                    return WritingResult(
                        final_text=candidate,
                        approved=True,
                        stop_reason=(
                            f"Text '{DONE_MARKER}' mentioned; "
                            f"length {_article_length(candidate)} in {lower}-{upper}"
                        ),
                        transcript=turns,
                        model=get_model_name(),
                        duration_seconds=perf_counter() - started_at,
                        prompt_tokens=sum(turn.prompt_tokens for turn in turns),
                        completion_tokens=sum(
                            turn.completion_tokens for turn in turns
                        ),
                    )
                if _has_unresolved_placeholders(candidate, brief):
                    review_feedback = (
                        "终稿仍含[待核验]占位符。删除相关表述或改写成"
                        "不依赖未核实事实的稳妥表达后再交付。"
                    )
                else:
                    review_feedback = _length_feedback(candidate, brief)
            else:
                review_feedback = review.content

            if review_round + 1 < MAX_REVIEW_ROUNDS:
                edited = await _run_agent_stage(
                    lambda: _make_editor_agent(client),
                    _editor_prompt(
                        brief,
                        edited.content,
                        feedback=review_feedback,
                    ),
                    retry_prompt=_editor_fallback_prompt(
                        brief,
                        edited.content,
                        feedback=review_feedback,
                    ),
                )
                turns.append(edited.turn)
                articles.append(edited.content)

        final_text = _best_article(articles, brief.word_count)
        return WritingResult(
            final_text=final_text,
            approved=False,
            stop_reason=(
                f"Reviewer rejected after {MAX_REVIEW_ROUNDS} rounds; "
                f"best length {_article_length(final_text)} in {lower}-{upper}"
            ),
            transcript=turns,
            model=get_model_name(),
            duration_seconds=perf_counter() - started_at,
            prompt_tokens=sum(turn.prompt_tokens for turn in turns),
            completion_tokens=sum(turn.completion_tokens for turn in turns),
        )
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
