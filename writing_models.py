from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ReferenceSource(BaseModel):
    """可供检索和核查的用户参考资料。"""

    id: str = Field(default="reference", max_length=100)
    title: str = Field(min_length=1, max_length=300)
    content: str = Field(min_length=1, max_length=50_000)
    url: str | None = Field(default=None, max_length=2_000)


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
    references: list[ReferenceSource] = Field(
        default_factory=list,
        max_length=10,
        description="用户提供的参考资料。",
    )


class OutlineSection(BaseModel):
    """文章大纲中的一个章节。"""

    heading: str = Field(min_length=1, max_length=200)
    key_points: list[str] = Field(min_length=1, max_length=8)
    target_chars: int = Field(ge=30, le=8_000)


class ArticleOutline(BaseModel):
    """内容策划智能体的结构化输出。"""

    thesis: str = Field(min_length=1, max_length=1_000)
    audience_takeaway: str = Field(min_length=1, max_length=1_000)
    title_options: list[str] = Field(min_length=1, max_length=5)
    sections: list[OutlineSection] = Field(min_length=1, max_length=12)
    risks: list[str] = Field(default_factory=list, max_length=10)


class ReviewDecision(BaseModel):
    """质量审稿智能体的结构化决策。"""

    approved: bool
    final_article: str = ""
    issues: list[str] = Field(default_factory=list, max_length=20)
    fact_safety_notes: list[str] = Field(default_factory=list, max_length=20)
    revision_instructions: list[str] = Field(default_factory=list, max_length=20)


class AgentTurn(BaseModel):
    """一次智能体发言或工具事件。"""

    agent: str
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    event: str = "message"


class WritingResult(BaseModel):
    """多智能体写作结果。"""

    final_text: str
    approved: bool
    stop_reason: str | None
    transcript: list[AgentTurn]
    model: str = "deepseek-flash"
    duration_seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    outline: ArticleOutline | None = None
    review: ReviewDecision | None = None


class WorkflowEvent(BaseModel):
    """工作流向前端发送的事件。"""

    type: Literal[
        "job_started",
        "stage_started",
        "agent_message",
        "tool_event",
        "outline_ready",
        "awaiting_outline_approval",
        "writing_started",
        "awaiting_final_approval",
        "job_completed",
        "job_failed",
        "job_cancelled",
    ]
    job_id: str
    message: str = ""
    agent: str | None = None
    stage: str | None = None
    data: dict[str, object] = Field(default_factory=dict)


class WorkflowJob(BaseModel):
    """可在进程重启后恢复的写作任务。"""

    job_id: str
    status: Literal[
        "queued",
        "outlining",
        "awaiting_outline_approval",
        "writing",
        "awaiting_final_approval",
        "completed",
        "failed",
        "cancelled",
    ] = "queued"
    brief: WritingBrief
    outline: ArticleOutline | None = None
    result: WritingResult | None = None
    error: str | None = None
    human_feedback: str = ""
    human_revision_count: int = 0
    created_at: datetime
    updated_at: datetime
    events: list[WorkflowEvent] = Field(default_factory=list)
    autogen_state: dict[str, Any] = Field(default_factory=dict)
