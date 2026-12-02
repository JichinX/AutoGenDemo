# AutoGen 多智能体写作

一个基于 AutoGen AgentChat 的可人工确认、可恢复、可观测多智能体写作应用。

## 架构

```text
用户写作任务 + 参考资料
   ↓
内容策划 outline_agent
   结构化 ArticleOutline
   ↓
【人工确认大纲 / 返工】
   ↓
AutoGen GraphFlow
   ├─ writer_agent   撰写
   ├─ editor_agent   编辑
   ├─ reviewer_agent 结构化审稿
   └─ 条件边：未通过则返回 editor_agent
   ↓
finalizer_agent 输出最终 Markdown
   ↓
【人工确认终稿 / 返工】
   ↓
完成任务
```

当前实现覆盖以下 AutoGen 能力：

- `AssistantAgent` 多角色智能体。
- `GraphFlow` 原生图编排与条件返工循环。
- `ArticleOutline`、`ReviewDecision` Pydantic 结构化输出。
- 函数工具：资料搜索、资料读取、事实证据查找。
- `ListMemory` 参考资料记忆与 RAG 上下文注入。
- `run_stream()` 实时 Agent、Memory 和 Tool 事件。
- 人工确认检查点：大纲确认和终稿确认。
- Agent/Team `save_state()` 状态快照。
- JSON 任务持久化、SSE 进度推送与中断恢复。
- `ReplayChatCompletionClient` 离线测试与真实 DeepSeek 集成测试。

`GraphFlow` 在 AutoGen 0.7.5 中仍标记为实验性 API，升级 AutoGen 时需要关注兼容性。

## 启动

项目要求 Python 3.14+，使用 `uv` 管理依赖。

```bash
uv sync
cp .env.example .env
```

模型配置：

```dotenv
AUTOGEN_BASE_URL=https://api.deepseek.com
AUTOGEN_MODEL=deepseek-flash
DEEPSEEK_API_KEY_FILE=/absolute/path/to/deepseek_api_key
```

也可以直接设置 `DEEPSEEK_API_KEY`。如果不配置密钥文件路径，程序会读取项目根目录的 `deepseek_api_key`。密钥文件、`.env` 和任务数据均已加入 `.gitignore`。

启动服务：

```bash
uv run uvicorn main:app --reload
```

访问 `http://127.0.0.1:8000/` 使用写作工作台，访问 `/docs` 调试 API。

## 前端工作流

1. 填写主题、读者、风格、字数、附加要求。
2. 可选粘贴参考资料，用于记忆检索和事实证据查找。
3. 查看 GraphFlow 的实时 SSE 事件。
4. 检查并确认结构化大纲，或提交修改意见返工。
5. GraphFlow 自动完成撰写、编辑、审稿和条件返工。
6. 检查最终文章并确认发布，或要求再修订一轮。
7. 完成后可复制或下载 Markdown。

## HTTP API

创建可恢复任务：

```bash
curl -X POST http://127.0.0.1:8000/api/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "topic": "小团队如何建立 AI 内容审核流程",
    "audience": "创业团队负责人",
    "style": "具体、克制、可执行",
    "word_count": 800,
    "requirements": [
      "给出三个人工审核关口",
      "不得编造统计数据"
    ],
    "references": [
      {
        "id": "policy",
        "title": "团队 AI 使用规范",
        "content": "涉及价格、合同和退款承诺时必须由负责人复核。"
      }
    ]
  }'
```

接口：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/api/jobs` | 创建任务并生成结构化大纲 |
| `GET` | `/api/jobs/{job_id}` | 查询持久化任务状态 |
| `GET` | `/api/jobs/{job_id}/events` | SSE 事件流 |
| `POST` | `/api/jobs/{job_id}/outline-decision` | 确认或返工大纲 |
| `POST` | `/api/jobs/{job_id}/final-decision` | 确认或返工终稿 |
| `POST` | `/api/jobs/{job_id}/cancel` | 取消任务 |
| `POST` | `/api/write` | 兼容的一步式自动写作接口 |

确认大纲：

```bash
curl -X POST http://127.0.0.1:8000/api/jobs/JOB_ID/outline-decision \
  -H "Content-Type: application/json" \
  -d '{"approved": true, "feedback": ""}'
```

确认终稿：

```bash
curl -X POST http://127.0.0.1:8000/api/jobs/JOB_ID/final-decision \
  -H "Content-Type: application/json" \
  -d '{"approved": true, "feedback": "可以发布"}'
```

任务状态持久化在 `data/jobs/*.json`，包括事件、大纲、结果和 AutoGen Agent/Team 状态快照。

## 命令行

```bash
uv run python writing_team.py \
  "企业如何负责任地采用生成式 AI" \
  --audience "中小企业管理者" \
  --words 1200 \
  --requirement "给出可落地的行动清单" \
  --verbose
```

命令行使用一步式自动完成模式，不包含人工确认暂停。

## 测试

离线测试使用 `ReplayChatCompletionClient`：

```bash
uv run pytest -q
```

测试覆盖：

- GraphFlow 顺序执行、条件返工和结构化终稿。
- 用户资料检索、证据查找和 `ListMemory`。
- 空响应重试、非法结构化大纲重试、工具事件序列化。
- Job 持久化、大纲确认、终稿确认、SSE 回放和 API。
- 前端资产和页面路由。

运行真实 DeepSeek 评测：

```bash
uv run python evals/run_deepseek_eval.py --fail-under 80
```

最新真实评测为 **98.33/100（A）**，三个场景全部通过。报告位于 `evals/results/latest.md` 和 `evals/results/latest.json`。

评测采用确定性规则、真实模型链路、场景矩阵和 LLM-as-a-judge。评分器与写作模型相同，存在一定自偏好风险，因此同时保留了结构性断言和完整轨迹。
