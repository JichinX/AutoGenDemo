import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from job_service import JobService, JobStore
from writing_models import WorkflowJob
from writing_team import (
    ConfigurationError,
    WritingBrief,
    WritingResult,
    get_model_name,
    run_writing_team,
)

logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
JOB_DIR = Path(os.getenv("AUTOGEN_JOB_DIR", BASE_DIR / "data" / "jobs"))
job_service = JobService(JobStore(JOB_DIR))

app = FastAPI(
    title="AutoGen 多智能体写作服务",
    description="策划、撰写、编辑和审稿智能体顺序协作，生成完整文章。",
    version="0.4.0",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class JobDecision(BaseModel):
    approved: bool
    feedback: str = ""


@app.get("/", include_in_schema=False)
async def root():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/healthz")
async def healthz():
    return {
        "status": "ok",
        "model": get_model_name(),
        "capabilities": [
            "graph_flow",
            "structured_output",
            "tools",
            "memory",
            "sse",
            "human_in_the_loop",
            "persistence",
        ],
    }


@app.post("/api/write", response_model=WritingResult)
async def write_article(brief: WritingBrief) -> WritingResult:
    try:
        return await run_writing_team(brief)
    except ConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Multi-agent writing task failed")
        raise HTTPException(
            status_code=502,
            detail="写作团队调用失败，请检查模型配置或稍后重试。",
        ) from exc


@app.post("/api/jobs", response_model=WorkflowJob, status_code=202)
async def create_writing_job(brief: WritingBrief) -> WorkflowJob:
    try:
        return await job_service.create_job(brief)
    except ConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}", response_model=WorkflowJob)
async def get_writing_job(job_id: str) -> WorkflowJob:
    try:
        return await job_service.store.load(job_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="写作任务不存在。") from exc


@app.get("/api/jobs/{job_id}/events")
async def stream_writing_job_events(
    job_id: str,
    after: int = Query(default=0, ge=0),
) -> StreamingResponse:
    if not await job_service.store.exists(job_id):
        raise HTTPException(status_code=404, detail="写作任务不存在。")
    return StreamingResponse(
        job_service.event_stream(job_id, after=after),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/jobs/{job_id}/outline-decision", response_model=WorkflowJob)
async def decide_outline(job_id: str, decision: JobDecision) -> WorkflowJob:
    try:
        return await job_service.approve_outline(
            job_id,
            approved=decision.approved,
            feedback=decision.feedback,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/final-decision", response_model=WorkflowJob)
async def decide_final(job_id: str, decision: JobDecision) -> WorkflowJob:
    try:
        return await job_service.approve_final(
            job_id,
            approved=decision.approved,
            feedback=decision.feedback,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/cancel", response_model=WorkflowJob)
async def cancel_writing_job(job_id: str) -> WorkflowJob:
    try:
        return await job_service.cancel_job(job_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="写作任务不存在。") from exc
