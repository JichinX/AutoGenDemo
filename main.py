import logging

from fastapi import FastAPI, HTTPException

from writing_team import (
    ConfigurationError,
    WritingBrief,
    WritingResult,
    get_model_name,
    run_writing_team,
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="AutoGen 多智能体写作服务",
    description="策划、撰写、编辑和审稿智能体顺序协作，生成完整文章。",
    version="0.2.0",
)


@app.get("/")
async def root():
    return {
        "message": "AutoGen 多智能体写作服务已启动",
        "docs": "/docs",
        "model": get_model_name(),
    }


@app.get("/healthz")
async def healthz():
    return {"status": "ok", "model": get_model_name()}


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
