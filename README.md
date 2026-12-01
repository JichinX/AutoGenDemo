# AutoGen 多智能体写作

这个项目使用 Microsoft AutoGen AgentChat 构建一条可运行的多智能体写作流水线：

```text
用户任务
   ↓
内容策划 outline_agent
   ↓
撰写编辑 writer_agent
   ↓
文字编辑 editor_agent
   ↓
质量审稿 reviewer_agent
   ↓
最终 Markdown 文章
```

四个 AutoGen 智能体由工作流协调器按固定顺序调用，每个阶段只接收必要上下文：

1. 内容策划生成带字数预算的大纲。
2. 撰写编辑生成初稿。
3. 文字编辑压缩或补足到目标长度，并删除未授权占位符。
4. 质量审稿同时检查字数、结构、事实安全和完成标记。

任一阶段返回空文本时最多尝试三次，编辑阶段第三次会切换到精简回退提示。终稿必须同时满足长度范围、无 `[待核验]` 占位符和 `[[WRITING_DONE]]` 标记；否则进入一轮定向返工。

## 启动

项目要求 Python 3.14+，依赖由 `uv` 管理。

```bash
uv sync
cp .env.example .env
```

在 `.env` 中填写模型配置：

```dotenv
AUTOGEN_BASE_URL=https://api.deepseek.com
AUTOGEN_MODEL=deepseek-flash
DEEPSEEK_API_KEY=your-key
```

也可以从密钥文件读取，避免把密钥写进 `.env`：

```dotenv
AUTOGEN_BASE_URL=https://api.deepseek.com
AUTOGEN_MODEL=deepseek-flash
DEEPSEEK_API_KEY_FILE=/absolute/path/to/deepseek_api_key
```

如果不指定 `DEEPSEEK_API_KEY_FILE`，程序会优先读取项目根目录的 `deepseek_api_key`。该文件已加入 `.gitignore`。

## 命令行使用

```bash
uv run python writing_team.py \
  "企业如何负责任地采用生成式 AI" \
  --audience "中小企业管理者" \
  --style "专业、务实、有案例感" \
  --words 1200 \
  --requirement "先解释价值，再说明风险" \
  --requirement "给出可落地的行动清单" \
  --verbose
```

去掉 `--verbose` 后只输出最终文章。

## HTTP API

启动服务：

```bash
uv run uvicorn main:app --reload
```

访问 `http://127.0.0.1:8000/docs` 可以调试接口，也可以直接请求：

```bash
curl -X POST http://127.0.0.1:8000/api/write \
  -H "Content-Type: application/json" \
  -d '{
    "topic": "企业如何负责任地采用生成式 AI",
    "audience": "中小企业管理者",
    "style": "专业、务实、有案例感",
    "word_count": 1200,
    "requirements": [
      "先解释价值，再说明风险",
      "给出可落地的行动清单"
    ]
  }'
```

响应包含 `final_text`、是否通过审稿的 `approved`、停止原因 `stop_reason`，以及每个智能体的 `transcript`。

## 测试

离线单元/接口测试使用 AutoGen 的 `ReplayChatCompletionClient`，不会消耗真实模型额度：

```bash
uv run pytest -q
```

运行真实 DeepSeek 多智能体评测：

```bash
AUTOGEN_API_KEY_FILE=/absolute/path/to/deepseek_api_key \
AUTOGEN_BASE_URL=https://api.deepseek.com \
AUTOGEN_MODEL=deepseek-flash \
uv run python evals/run_deepseek_eval.py --fail-under 80
```

评测采用三个场景用例，结合以下策略：

- 离线单测与真实端到端测试分层。
- 场景矩阵覆盖常规任务、强格式约束和事实安全。
- 确定性规则检查标题、结构、禁用词、篇幅和伪造来源。
- 同模型 LLM-as-a-judge 按六项 rubric 评分，并披露自偏好风险。
- 记录每个智能体的轨迹、耗时和 token 用量。

综合满分 100 分：多智能体协作 20 分、任务遵循 25 分、格式结构 15 分、内容质量 25 分、事实安全 15 分。结果写入 `evals/results/`，其中 `latest.md` 和 `latest.json` 保存最近一次报告。

当前 `deepseek-flash` 的最终真实评测为 **97.50/100（A）**，三个场景均通过。详细结果见 `evals/results/latest.md`。

## 后续扩展

- 将内容策划替换为真实检索智能体，并接入企业知识库或 RAG。
- 增加事实核查智能体，对数字、人物和引用做来源验证。
- 使用 `SelectorGroupChat`，按任务动态选择下一个智能体。
- 为长文增加章节级并行写作和统一风格校对。
- 将团队快照保存到数据库，支持暂停、人工修改和断点续写。
