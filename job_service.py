from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncGenerator, Callable
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Literal

from autogen_core.models import ChatCompletionClient

from knowledge import build_knowledge_tools, build_reference_memory, KnowledgeBase
from writing_models import (
    AgentTurn,
    ArticleOutline,
    WorkflowEvent,
    WorkflowJob,
    WritingBrief,
)
from writing_team import (
    RetryingChatCompletionClient,
    create_model_client,
    run_outline_with_stream,
    run_writing_graph_with_stream,
)

TerminalStatus = Literal["completed", "failed", "cancelled"]
TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


class JobStore:
    """以 JSON 文件持久化工作流状态。"""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, job_id: str) -> Path:
        if not job_id or any(char not in "0123456789abcdef" for char in job_id):
            raise ValueError("无效的 job_id")
        return self.root / f"{job_id}.json"

    async def save(self, job: WorkflowJob) -> None:
        path = self._path(job.job_id)
        temp_path = path.with_suffix(".tmp")
        payload = job.model_dump_json(indent=2)

        def write() -> None:
            temp_path.write_text(payload, encoding="utf-8")
            temp_path.replace(path)

        await asyncio.to_thread(write)

    async def load(self, job_id: str) -> WorkflowJob:
        path = self._path(job_id)

        def read() -> str:
            return path.read_text(encoding="utf-8")

        payload = await asyncio.to_thread(read)
        return WorkflowJob.model_validate_json(payload)

    async def exists(self, job_id: str) -> bool:
        return await asyncio.to_thread(self._path(job_id).is_file)


class JobService:
    """管理立项、暂停、人工确认、流式事件和持久化恢复。"""

    def __init__(
        self,
        store: JobStore,
        *,
        model_client: ChatCompletionClient | None = None,
        model_client_factory: Callable[[], ChatCompletionClient] = create_model_client,
    ) -> None:
        self.store = store
        self._model_client = model_client
        self._model_client_factory = model_client_factory
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def _lock(self, job_id: str) -> asyncio.Lock:
        return self._locks.setdefault(job_id, asyncio.Lock())

    def _open_client(self) -> tuple[RetryingChatCompletionClient, bool]:
        delegate = self._model_client or self._model_client_factory()
        return RetryingChatCompletionClient(delegate), self._model_client is None

    async def emit(
        self,
        job_id: str,
        event_type: str,
        message: str = "",
        *,
        agent: str | None = None,
        stage: str | None = None,
        data: dict[str, object] | None = None,
    ) -> None:
        async with self._lock(job_id):
            job = await self.store.load(job_id)
            event = WorkflowEvent(
                type=event_type,
                job_id=job_id,
                message=message,
                agent=agent,
                stage=stage,
                data=data or {},
            )
            job.events.append(event)
            job.updated_at = datetime.now(timezone.utc)
            await self.store.save(job)

    async def create_job(self, brief: WritingBrief) -> WorkflowJob:
        now = datetime.now(timezone.utc)
        job_id = uuid.uuid4().hex[:12]
        job = WorkflowJob(
            job_id=job_id,
            brief=brief,
            created_at=now,
            updated_at=now,
        )
        job.events.append(
            WorkflowEvent(
                type="job_started",
                job_id=job_id,
                message="写作任务已创建",
            )
        )
        await self.store.save(job)
        self._start_task(job_id, self._run_outline(job_id))
        return await self.store.load(job_id)

    def _start_task(self, job_id: str, coroutine) -> None:
        task = asyncio.create_task(coroutine)
        self._tasks[job_id] = task

        def cleanup(completed: asyncio.Task[None]) -> None:
            if self._tasks.get(job_id) is completed:
                self._tasks.pop(job_id, None)

        task.add_done_callback(cleanup)

    async def _update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        outline: ArticleOutline | None = None,
        result=None,
        error: str | None = None,
        human_feedback: str | None = None,
        autogen_state: dict[str, object] | None = None,
    ) -> WorkflowJob:
        async with self._lock(job_id):
            job = await self.store.load(job_id)
            if status is not None:
                job.status = status
            if outline is not None:
                job.outline = outline
            if result is not None:
                job.result = result
            if error is not None:
                job.error = error
            if human_feedback is not None:
                job.human_feedback = human_feedback
            if autogen_state is not None:
                job.autogen_state.update(autogen_state)
            job.updated_at = datetime.now(timezone.utc)
            await self.store.save(job)
            return job

    async def _event_callback(
        self,
        job_id: str,
        event_type: str,
        message: str,
        data: dict[str, object],
    ) -> None:
        await self.emit(
            job_id,
            event_type,
            message,
            agent=str(data.get("agent") or "") or None,
            stage=str(data.get("stage") or "") or None,
            data=data,
        )

    async def _run_outline(self, job_id: str, feedback: str = "") -> None:
        client: RetryingChatCompletionClient | None = None
        close_client = False
        try:
            await self._update_job(
                job_id,
                status="outlining",
                error=None,
                human_feedback=feedback,
            )
            await self.emit(
                job_id,
                "stage_started",
                "内容策划开始生成结构化大纲",
                stage="outline",
            )
            job = await self.store.load(job_id)
            client, close_client = self._open_client()
            knowledge_base = KnowledgeBase.from_brief(job.brief)
            memory = await build_reference_memory(knowledge_base)
            outline_stage = await run_outline_with_stream(
                job.brief,
                client,
                memory=[memory],
                feedback=feedback,
                on_event=lambda event_type, message, data: self._event_callback(
                    job_id, event_type, message, data
                ),
            )
            await self._update_job(
                job_id,
                status="awaiting_outline_approval",
                outline=outline_stage.outline,
                autogen_state={
                    "outline_agent": outline_stage.agent_state,
                    "outline_turn": outline_stage.turn.model_dump(),
                },
            )
            await self.emit(
                job_id,
                "outline_ready",
                "结构化大纲已生成，等待人工确认",
                stage="outline",
                data={"outline": outline_stage.outline.model_dump()},
            )
            await self.emit(
                job_id,
                "awaiting_outline_approval",
                "请确认大纲，或填写修改意见后重新生成",
                stage="outline",
            )
        except asyncio.CancelledError:
            await self._update_job(job_id, status="cancelled", error="任务已取消")
            raise
        except Exception as exc:
            await self._update_job(job_id, status="failed", error=str(exc))
            await self.emit(job_id, "job_failed", str(exc))
        finally:
            if close_client and client is not None:
                await client.close()

    async def approve_outline(
        self,
        job_id: str,
        *,
        approved: bool,
        feedback: str = "",
    ) -> WorkflowJob:
        job = await self.store.load(job_id)
        if job.status != "awaiting_outline_approval":
            raise ValueError("当前任务不在大纲确认阶段")
        if approved:
            await self._update_job(
                job_id,
                status="writing",
                human_feedback=feedback,
            )
            await self.emit(
                job_id,
                "writing_started",
                "大纲已确认，GraphFlow 开始撰写",
                stage="writing",
            )
            self._start_task(job_id, self._run_writing(job_id, feedback=feedback))
        else:
            await self._update_job(job_id, status="outlining")
            self._start_task(job_id, self._run_outline(job_id, feedback=feedback))
        return await self.store.load(job_id)

    async def _run_writing(
        self,
        job_id: str,
        *,
        feedback: str = "",
    ) -> None:
        client: RetryingChatCompletionClient | None = None
        close_client = False
        try:
            job = await self.store.load(job_id)
            if job.outline is None:
                raise RuntimeError("缺少已确认的大纲")
            await self._update_job(job_id, status="writing", error=None)
            await self.emit(
                job_id,
                "stage_started",
                "GraphFlow 开始撰写、编辑和审稿",
                stage="writing",
            )
            client, close_client = self._open_client()
            knowledge_base = KnowledgeBase.from_brief(job.brief)
            memory = await build_reference_memory(knowledge_base)
            tools = build_knowledge_tools(knowledge_base)
            outline_turn_data = job.autogen_state.get("outline_turn")
            outline_turn = (
                AgentTurn.model_validate(outline_turn_data)
                if isinstance(outline_turn_data, dict)
                else AgentTurn(
                    agent="内容策划",
                    content=job.outline.model_dump_json(indent=2),
                )
            )
            initial_turns = [
                AgentTurn(agent="用户任务", content=job.brief.topic),
                outline_turn,
            ]
            previous_article = job.result.final_text if job.result else ""
            graph_stage = await run_writing_graph_with_stream(
                job.brief,
                job.outline,
                client,
                tools=tools.all,
                memory=[memory],
                initial_turns=initial_turns,
                feedback=feedback,
                previous_article=previous_article,
                started_at=perf_counter(),
                on_event=lambda event_type, message, data: self._event_callback(
                    job_id, event_type, message, data
                ),
            )
            await self._update_job(
                job_id,
                status="awaiting_final_approval",
                result=graph_stage.result,
                autogen_state={"team": graph_stage.team_state},
            )
            await self.emit(
                job_id,
                "awaiting_final_approval",
                "智能体流程完成，等待人工确认终稿",
                stage="final_review",
                data={"approved_by_ai": graph_stage.result.approved},
            )
        except asyncio.CancelledError:
            await self._update_job(job_id, status="cancelled", error="任务已取消")
            raise
        except Exception as exc:
            await self._update_job(job_id, status="failed", error=str(exc))
            await self.emit(job_id, "job_failed", str(exc))
        finally:
            if close_client and client is not None:
                await client.close()

    async def approve_final(
        self,
        job_id: str,
        *,
        approved: bool,
        feedback: str = "",
        max_revisions: int = 2,
    ) -> WorkflowJob:
        job = await self.store.load(job_id)
        if job.status != "awaiting_final_approval":
            raise ValueError("当前任务不在终稿确认阶段")
        if approved:
            await self._update_job(job_id, status="completed", human_feedback=feedback)
            await self.emit(
                job_id,
                "job_completed",
                "人工已确认终稿，任务完成",
                stage="completed",
            )
        else:
            if job.human_revision_count >= max_revisions:
                raise ValueError("已达到人工返工次数上限")
            async with self._lock(job_id):
                job = await self.store.load(job_id)
                job.human_revision_count += 1
                job.status = "writing"
                job.human_feedback = feedback
                job.updated_at = datetime.now(timezone.utc)
                await self.store.save(job)
            await self.emit(
                job_id,
                "writing_started",
                "人工要求返工，GraphFlow 开始修订",
                stage="writing",
            )
            self._start_task(job_id, self._run_writing(job_id, feedback=feedback))
        return await self.store.load(job_id)

    async def cancel_job(self, job_id: str) -> WorkflowJob:
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
        job = await self._update_job(
            job_id,
            status="cancelled",
            error="任务已取消",
        )
        await self.emit(job_id, "job_cancelled", "任务已取消")
        return await self.store.load(job_id)

    async def wait_until(
        self,
        job_id: str,
        statuses: set[str],
        *,
        timeout: float = 10.0,
    ) -> WorkflowJob:
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            job = await self.store.load(job_id)
            if job.status in statuses:
                return job
            if job.status in TERMINAL_STATUSES and job.status not in statuses:
                return job
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(f"等待任务状态超时：{statuses}")
            await asyncio.sleep(0.02)

    async def event_stream(
        self,
        job_id: str,
        *,
        after: int = 0,
        poll_interval: float = 0.35,
    ) -> AsyncGenerator[str, None]:
        index = max(after, 0)
        while True:
            job = await self.store.load(job_id)
            for event_index, event in enumerate(job.events[index:], start=index):
                payload = json.dumps(event.model_dump(mode="json"), ensure_ascii=False)
                yield f"id: {event_index}\nevent: workflow\ndata: {payload}\n\n"
            index = len(job.events)
            if job.status in TERMINAL_STATUSES:
                break
            yield ": keep-alive\n\n"
            await asyncio.sleep(poll_interval)
