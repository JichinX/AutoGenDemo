const EXAMPLES = {
  "ai-team": {
    topic: "小团队如何用 AI 每周节省 5 小时重复工作",
    audience: "10 人以下的创业团队",
    style: "具体、克制、可执行",
    wordCount: 900,
    requirements: [
      "给出会议记录、对外内容、周报或资料归档三个低风险落地方向",
      "每个方向说明人工复核边界",
      "包含一份可执行的检查清单",
      "不得编造统计数据和来源",
    ],
  },
  "ai-customer": {
    topic: "AI 客服上线前需要完成的准备工作",
    audience: "SaaS 产品负责人",
    style: "专业、简洁、务实",
    wordCount: 900,
    requirements: [
      "标题使用：AI 客服上线前的四道关",
      "正文包含恰好四个二级标题",
      "说明人工接管、隐私保护和回退机制",
      "不得承诺零风险",
    ],
  },
  "future-work": {
    topic: "AI 是否会让大多数白领工作消失",
    audience: "关心职业发展的普通读者",
    style: "平衡、审慎、避免技术乐观主义和恐慌叙事",
    wordCount: 1200,
    requirements: [
      "分别讨论任务自动化、岗位重组和职业能力变化",
      "不得给出确定性的就业预测",
      "不得编造调查、研究、百分比或专家引语",
      "给出个人行动建议",
    ],
  },
};

const STAGES = [
  {
    title: "内容策划正在搭建文章骨架",
    detail: "先梳理读者、观点和章节字数预算。",
  },
  {
    title: "撰写编辑正在完成第一稿",
    detail: "把大纲扩展成完整、有逻辑的文章。",
  },
  {
    title: "文字编辑正在压缩与校正",
    detail: "检查篇幅、结构、事实边界与可读性。",
  },
  {
    title: "质量审稿正在进行最终验收",
    detail: "确认约束、事实安全和发布完成标记。",
  },
];

const elements = {
  form: document.querySelector("#writing-form"),
  topic: document.querySelector("#topic"),
  topicCount: document.querySelector("#topic-count"),
  audience: document.querySelector("#audience"),
  style: document.querySelector("#style"),
  wordCount: document.querySelector("#word-count"),
  requirementList: document.querySelector("#requirement-list"),
  addRequirement: document.querySelector("#add-requirement"),
  referenceTitle: document.querySelector("#reference-title"),
  referenceContent: document.querySelector("#reference-content"),
  submitButton: document.querySelector("#submit-button"),
  modelPill: document.querySelector("#model-pill"),
  modelName: document.querySelector("#model-name"),
  studioTitle: document.querySelector("#studio-title"),
  resultBadge: document.querySelector("#result-badge"),
  emptyState: document.querySelector("#empty-state"),
  loadingState: document.querySelector("#loading-state"),
  errorState: document.querySelector("#error-state"),
  resultState: document.querySelector("#result-state"),
  loadingTitle: document.querySelector("#loading-title"),
  loadingDetail: document.querySelector("#loading-detail"),
  progressBar: document.querySelector("#progress-bar"),
  stageTrack: document.querySelector("#stage-track"),
  liveEventMessage: document.querySelector("#live-event-message"),
  elapsedTime: document.querySelector("#elapsed-time"),
  cancelButton: document.querySelector("#cancel-button"),
  retryButton: document.querySelector("#retry-button"),
  errorMessage: document.querySelector("#error-message"),
  outlineCheckpoint: document.querySelector("#outline-checkpoint"),
  outlineThesis: document.querySelector("#outline-thesis"),
  outlineTakeaway: document.querySelector("#outline-takeaway"),
  outlineTitles: document.querySelector("#outline-titles"),
  outlineSections: document.querySelector("#outline-sections"),
  outlineFeedback: document.querySelector("#outline-feedback"),
  approveOutline: document.querySelector("#approve-outline"),
  rejectOutline: document.querySelector("#reject-outline"),
  finalCheckpoint: document.querySelector("#final-checkpoint"),
  finalFeedback: document.querySelector("#final-feedback"),
  approveFinal: document.querySelector("#approve-final"),
  rejectFinal: document.querySelector("#reject-final"),
  approvalBadge: document.querySelector("#approval-badge"),
  durationMeta: document.querySelector("#duration-meta"),
  tokenMeta: document.querySelector("#token-meta"),
  articleContent: document.querySelector("#article-content"),
  articleActions: document.querySelector("#article-actions"),
  copyButton: document.querySelector("#copy-button"),
  downloadButton: document.querySelector("#download-button"),
  transcriptCount: document.querySelector("#transcript-count"),
  transcriptList: document.querySelector("#transcript-list"),
  toast: document.querySelector("#toast"),
};

let activeController = null;
let activeJobId = null;
let eventSource = null;
let loadingTimer = null;
let toastTimer = null;
let currentResult = null;
let currentTopic = "";
let currentStageIndex = 0;

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatInline(value) {
  let text = escapeHtml(value);
  text = text.replace(/`([^`]+)`/g, "<code>$1</code>");
  text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/(^|[^*])\*([^*]+)\*/g, "$1<em>$2</em>");
  return text;
}

function renderMarkdown(markdown) {
  const lines = String(markdown).replaceAll("\r\n", "\n").split("\n");
  const html = [];
  let paragraph = [];
  let listType = null;
  let inCode = false;
  let codeLines = [];

  const flushParagraph = () => {
    if (!paragraph.length) return;
    html.push(`<p>${paragraph.map(formatInline).join("<br>")}</p>`);
    paragraph = [];
  };

  const closeList = () => {
    if (!listType) return;
    html.push(`</${listType}>`);
    listType = null;
  };

  const openList = (type) => {
    flushParagraph();
    if (listType === type) return;
    closeList();
    listType = type;
    html.push(`<${type}>`);
  };

  for (const line of lines) {
    if (/^```/.test(line.trim())) {
      flushParagraph();
      closeList();
      if (inCode) {
        html.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
        codeLines = [];
      }
      inCode = !inCode;
      continue;
    }

    if (inCode) {
      codeLines.push(line);
      continue;
    }

    if (!line.trim()) {
      flushParagraph();
      closeList();
      continue;
    }

    const heading = line.match(/^(#{1,4})\s+(.+)$/);
    if (heading) {
      flushParagraph();
      closeList();
      const level = heading[1].length;
      html.push(`<h${level}>${formatInline(heading[2])}</h${level}>`);
      continue;
    }

    if (/^\s*([-*_])\1\1+\s*$/.test(line)) {
      flushParagraph();
      closeList();
      html.push("<hr>");
      continue;
    }

    const unordered = line.match(/^\s*[-*+]\s+(.+)$/);
    if (unordered) {
      openList("ul");
      html.push(`<li>${formatInline(unordered[1])}</li>`);
      continue;
    }

    const ordered = line.match(/^\s*\d+[.)]\s+(.+)$/);
    if (ordered) {
      openList("ol");
      html.push(`<li>${formatInline(ordered[1])}</li>`);
      continue;
    }

    const quote = line.match(/^\s*>\s?(.*)$/);
    if (quote) {
      flushParagraph();
      closeList();
      html.push(`<blockquote><p>${formatInline(quote[1])}</p></blockquote>`);
      continue;
    }

    closeList();
    paragraph.push(line);
  }

  if (inCode && codeLines.length) {
    html.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
  }
  flushParagraph();
  closeList();
  return html.join("");
}

function updateTopicCount() {
  elements.topicCount.textContent = String(elements.topic.value.length);
}

function renumberRequirements() {
  const rows = [...elements.requirementList.querySelectorAll(".requirement-row")];
  rows.forEach((row, index) => {
    row.querySelector(".requirement-index").textContent = String(index + 1).padStart(2, "0");
    row.querySelector(".remove-requirement").disabled = rows.length === 1;
  });
}

function addRequirement(value = "") {
  const row = document.createElement("div");
  row.className = "requirement-row";

  const index = document.createElement("span");
  index.className = "requirement-index";

  const input = document.createElement("input");
  input.type = "text";
  input.maxLength = 300;
  input.placeholder = "输入一项必须满足或必须避免的要求";
  input.value = value;

  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "icon-button remove-requirement";
  remove.setAttribute("aria-label", "删除要求");
  remove.textContent = "×";

  row.append(index, input, remove);
  elements.requirementList.append(row);
  renumberRequirements();
  if (!value) input.focus();
}

function setRequirements(requirements) {
  elements.requirementList.replaceChildren();
  const items = requirements.length ? requirements : [""];
  items.forEach((item) => addRequirement(item));
}

function getRequirements() {
  return [...elements.requirementList.querySelectorAll("input")]
    .map((input) => input.value.trim())
    .filter(Boolean);
}

function getReferences() {
  const content = elements.referenceContent.value.trim();
  if (!content) return [];
  return [
    {
      id: "user_reference",
      title: elements.referenceTitle.value.trim() || "用户参考资料",
      content,
    },
  ];
}

function applyExample(name) {
  const example = EXAMPLES[name];
  if (!example) return;
  elements.topic.value = example.topic;
  elements.audience.value = example.audience;
  elements.style.value = example.style;
  elements.wordCount.value = String(example.wordCount);
  setRequirements(example.requirements);
  updateTopicCount();
  syncQuickCounts();
  elements.topic.focus();
  showToast("示例任务已填入");
}

function syncQuickCounts() {
  const value = Number(elements.wordCount.value);
  document.querySelectorAll(".quick-counts button").forEach((button) => {
    button.classList.toggle("active", Number(button.dataset.count) === value);
  });
}

function showOnly(state) {
  const states = [
    elements.emptyState,
    elements.loadingState,
    elements.errorState,
    elements.resultState,
  ];
  states.forEach((item) => {
    item.hidden = item !== state;
  });
}

function setHeader(title, badge = "") {
  elements.studioTitle.textContent = title;
  elements.resultBadge.hidden = !badge;
  elements.resultBadge.textContent = badge;
}

function applyStage(stage, message = "") {
  const stageIndex = {
    outline: 0,
    writing: 1,
    editing: 2,
    review: 3,
    final_review: 3,
    finalizing: 3,
  }[stage];
  if (stageIndex === undefined) return;
  currentStageIndex = stageIndex;
  const copy = STAGES[stageIndex];
  elements.loadingTitle.textContent = copy.title;
  elements.loadingDetail.textContent = copy.detail;
  elements.progressBar.style.width = `${16 + stageIndex * 24}%`;
  [...elements.stageTrack.children].forEach((item, index) => {
    item.classList.toggle("active", index === stageIndex);
    item.classList.toggle("complete", index < stageIndex);
  });
  if (message) elements.liveEventMessage.textContent = message;
}

function showLoading(message = "正在建立实时事件连接…") {
  showOnly(elements.loadingState);
  setHeader("写作团队正在工作", "运行中");
  elements.submitButton.disabled = true;
  elements.submitButton.querySelector("span").textContent = "团队协作中…";
  elements.liveEventMessage.textContent = message;
  elements.outlineCheckpoint.hidden = true;
  elements.finalCheckpoint.hidden = true;
  const startedAt = Date.now();

  const tick = () => {
    const elapsedSeconds = Math.floor((Date.now() - startedAt) / 1000);
    const minutes = String(Math.floor(elapsedSeconds / 60)).padStart(2, "0");
    const seconds = String(elapsedSeconds % 60).padStart(2, "0");
    elements.elapsedTime.textContent = `${minutes}:${seconds}`;
  };

  tick();
  applyStage("outline", message);
  loadingTimer = window.setInterval(tick, 1000);
}

function stopLoading() {
  window.clearInterval(loadingTimer);
  loadingTimer = null;
  elements.submitButton.disabled = false;
  elements.submitButton.querySelector("span").textContent = "启动写作团队";
}

function showError(message) {
  stopLoading();
  showOnly(elements.errorState);
  setHeader("写作任务未完成", "出错");
  elements.errorMessage.textContent = message;
}

function formatDuration(value) {
  const seconds = Math.max(0, Number(value) || 0);
  if (seconds < 60) return `${seconds.toFixed(1)} 秒`;
  const minutes = Math.floor(seconds / 60);
  const rest = Math.round(seconds % 60);
  return `${minutes} 分 ${rest} 秒`;
}

function renderOutline(job, awaiting = true) {
  const outline = job.outline;
  if (!outline) return;
  stopLoading();
  showOnly(elements.resultState);
  setHeader(
    awaiting ? "大纲已准备好" : "大纲已更新",
    awaiting ? "等待确认" : "修订中",
  );
  elements.outlineCheckpoint.hidden = !awaiting;
  elements.approveOutline.disabled = false;
  elements.rejectOutline.disabled = false;
  elements.finalCheckpoint.hidden = true;
  elements.articleContent.hidden = true;
  elements.articleActions.hidden = true;
  document.querySelector(".transcript").hidden = true;
  elements.outlineThesis.textContent = outline.thesis || "";
  elements.outlineTakeaway.textContent = outline.audience_takeaway || "";
  elements.outlineTitles.replaceChildren();
  (outline.title_options || []).forEach((title) => {
    const pill = document.createElement("span");
    pill.textContent = title;
    elements.outlineTitles.append(pill);
  });
  elements.outlineSections.replaceChildren();
  (outline.sections || []).forEach((section, index) => {
    const row = document.createElement("div");
    row.className = "outline-section";
    const number = document.createElement("i");
    number.textContent = String(index + 1).padStart(2, "0");
    const content = document.createElement("span");
    content.textContent = `${section.heading}：${(section.key_points || []).join("；")}`;
    const budget = document.createElement("small");
    budget.textContent = `${section.target_chars} 字`;
    row.append(number, content, budget);
    elements.outlineSections.append(row);
  });
  if (awaiting) {
    elements.outlineFeedback.focus();
    document.querySelector(".studio").scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

function renderResult(result, { awaitingFinal = false } = {}) {
  currentResult = result;
  currentTopic = elements.topic.value.trim();
  showOnly(elements.resultState);
  setHeader(
    awaitingFinal ? "终稿等待人工确认" : "文章已经准备好",
    awaitingFinal ? "等待确认" : result.approved ? "审稿通过" : "待复核",
  );
  elements.outlineCheckpoint.hidden = true;
  elements.finalCheckpoint.hidden = !awaitingFinal;
  elements.approveFinal.disabled = false;
  elements.rejectFinal.disabled = false;
  elements.articleContent.hidden = false;
  elements.articleActions.hidden = false;
  document.querySelector(".transcript").hidden = false;

  elements.approvalBadge.textContent = result.approved ? "审稿通过" : "未通过审稿";
  elements.approvalBadge.classList.toggle("needs-review", !result.approved);
  elements.durationMeta.textContent = `耗时 ${formatDuration(result.duration_seconds)}`;

  const promptTokens = Number(result.prompt_tokens) || 0;
  const completionTokens = Number(result.completion_tokens) || 0;
  elements.tokenMeta.textContent = `${promptTokens + completionTokens} tokens`;
  elements.articleContent.innerHTML = renderMarkdown(result.final_text || "");

  const turns = Array.isArray(result.transcript) ? result.transcript : [];
  elements.transcriptCount.textContent = `${turns.length} 条记录`;
  elements.transcriptList.replaceChildren();

  turns.forEach((turn, index) => {
    const details = document.createElement("details");
    details.className = "transcript-item";
    const summary = document.createElement("summary");
    const tokens = Number(turn.prompt_tokens || 0) + Number(turn.completion_tokens || 0);
    summary.textContent = `${String(index + 1).padStart(2, "0")} · ${turn.agent}${
      tokens ? ` · ${tokens} tokens` : ""
    }`;
    const content = document.createElement("pre");
    content.textContent = turn.content || "";
    details.append(summary, content);
    elements.transcriptList.append(details);
  });

  if (window.innerWidth <= 1080) {
    document.querySelector(".studio").scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

function errorDetail(payload) {
  if (!payload) return "服务器没有返回详细原因。";
  if (typeof payload.detail === "string") return payload.detail;
  if (Array.isArray(payload.detail)) {
    return payload.detail.map((item) => item.msg || String(item)).join("；");
  }
  return "请检查模型配置、网络状态或稍后重试。";
}

async function submitWriting(event) {
  event.preventDefault();
  if (!elements.form.reportValidity()) return;

  closeEventStream();
  activeController?.abort();
  activeController = new AbortController();
  const payload = {
    topic: elements.topic.value.trim(),
    audience: elements.audience.value.trim(),
    style: elements.style.value.trim(),
    word_count: Number(elements.wordCount.value),
    requirements: getRequirements(),
    references: getReferences(),
  };

  showLoading("正在创建可恢复写作任务…");
  try {
    const response = await fetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: activeController.signal,
    });
    const data = await response.json().catch(() => null);
    if (!response.ok) {
      throw new Error(errorDetail(data));
    }
    activeJobId = data.job_id;
    connectJobEvents(activeJobId);
  } catch (error) {
    if (error.name === "AbortError") {
      showError("已取消创建写作任务。");
      return;
    }
    showError(error.message || "请求失败，请稍后重试。");
  } finally {
    activeController = null;
  }
}

async function fetchJob() {
  if (!activeJobId) throw new Error("当前没有活动任务。");
  const response = await fetch(`/api/jobs/${activeJobId}`);
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error(errorDetail(data));
  return data;
}

function closeEventStream() {
  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }
}

function connectJobEvents(jobId) {
  closeEventStream();
  eventSource = new EventSource(`/api/jobs/${jobId}/events`);
  eventSource.addEventListener("workflow", (event) => {
    try {
      handleWorkflowEvent(JSON.parse(event.data));
    } catch {
      elements.liveEventMessage.textContent = "收到一条无法解析的工作流事件。";
    }
  });
  eventSource.onerror = () => {
    if (eventSource) {
      elements.liveEventMessage.textContent = "实时连接中断，正在自动重连…";
    }
  };
}

async function handleWorkflowEvent(event) {
  const data = event.data || {};
  switch (event.type) {
    case "job_started":
      elements.liveEventMessage.textContent = event.message;
      break;
    case "stage_started":
      showLoading(event.message);
      applyStage(event.stage, event.message);
      break;
    case "agent_message":
      applyStage(
        data.stage || event.stage,
        `${data.agent || "智能体"}已完成一次结构化输出`,
      );
      break;
    case "tool_event":
      elements.liveEventMessage.textContent =
        data.phase === "request"
          ? `${data.agent || "智能体"}正在检索参考资料`
          : "参考资料检索结果已返回";
      break;
    case "outline_ready": {
      const job = await fetchJob();
      renderOutline(job, true);
      break;
    }
    case "awaiting_outline_approval": {
      const job = await fetchJob();
      renderOutline(job, true);
      break;
    }
    case "writing_started":
      showLoading("大纲已确认，GraphFlow 正在撰写文章…");
      applyStage("writing", event.message);
      break;
    case "awaiting_final_approval": {
      const job = await fetchJob();
      if (job.result) renderResult(job.result, { awaitingFinal: true });
      break;
    }
    case "job_completed": {
      const job = await fetchJob();
      if (job.result) renderResult(job.result);
      showToast("终稿已确认，任务完成");
      closeEventStream();
      break;
    }
    case "job_failed":
      showError(event.message || "写作任务失败。");
      closeEventStream();
      break;
    case "job_cancelled":
      showError("写作任务已取消。");
      closeEventStream();
      break;
    default:
      if (event.message) elements.liveEventMessage.textContent = event.message;
  }
}

async function sendDecision(kind, approved) {
  if (!activeJobId) return;
  const isOutline = kind === "outline";
  const feedback = isOutline
    ? elements.outlineFeedback.value.trim()
    : elements.finalFeedback.value.trim();
  const buttons = isOutline
    ? [elements.approveOutline, elements.rejectOutline]
    : [elements.approveFinal, elements.rejectFinal];
  buttons.forEach((button) => {
    button.disabled = true;
  });

  try {
    const response = await fetch(
      `/api/jobs/${activeJobId}/${kind}-decision`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ approved, feedback }),
      },
    );
    const data = await response.json().catch(() => null);
    if (!response.ok) throw new Error(errorDetail(data));

    if (isOutline) {
      elements.outlineFeedback.value = "";
      showLoading(
        approved
          ? "大纲已确认，正在启动 GraphFlow…"
          : "正在根据你的意见重新生成大纲…",
      );
    } else if (approved) {
      renderResult(data.result);
      showToast("终稿已确认");
    } else {
      elements.finalFeedback.value = "";
      showLoading("正在根据人工反馈修订终稿…");
      applyStage("editing", "人工返工已开始");
    }
  } catch (error) {
    showToast(error.message || "提交确认失败");
    buttons.forEach((button) => {
      button.disabled = false;
    });
  }
}

async function cancelCurrentJob() {
  closeEventStream();
  activeController?.abort();
  if (!activeJobId) return;
  try {
    await fetch(`/api/jobs/${activeJobId}/cancel`, { method: "POST" });
  } finally {
    showError("已取消当前写作任务。");
  }
}

async function copyMarkdown() {
  if (!currentResult?.final_text) return;
  try {
    await navigator.clipboard.writeText(currentResult.final_text);
    showToast("Markdown 已复制");
  } catch {
    const textarea = document.createElement("textarea");
    textarea.value = currentResult.final_text;
    textarea.style.position = "fixed";
    textarea.style.opacity = "0";
    document.body.append(textarea);
    textarea.select();
    document.execCommand("copy");
    textarea.remove();
    showToast("Markdown 已复制");
  }
}

function downloadMarkdown() {
  if (!currentResult?.final_text) return;
  const blob = new Blob([currentResult.final_text], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  const safeName = (currentTopic || "article")
    .replace(/[\\/:*?"<>|]/g, "")
    .slice(0, 36)
    .trim();
  link.href = url;
  link.download = `${safeName || "article"}.md`;
  link.click();
  URL.revokeObjectURL(url);
  showToast("文章已下载");
}

function showToast(message) {
  window.clearTimeout(toastTimer);
  elements.toast.textContent = message;
  elements.toast.classList.add("visible");
  toastTimer = window.setTimeout(() => {
    elements.toast.classList.remove("visible");
  }, 1800);
}

async function loadHealth() {
  try {
    const response = await fetch("/healthz");
    if (!response.ok) throw new Error("unhealthy");
    const data = await response.json();
    elements.modelName.textContent = data.model || "模型已连接";
    elements.modelPill.classList.add("online");
  } catch {
    elements.modelName.textContent = "模型状态未知";
    elements.modelPill.classList.add("offline");
  }
}

elements.topic.addEventListener("input", updateTopicCount);
elements.wordCount.addEventListener("input", syncQuickCounts);
elements.form.addEventListener("submit", submitWriting);
elements.addRequirement.addEventListener("click", () => addRequirement());
elements.requirementList.addEventListener("click", (event) => {
  const button = event.target.closest(".remove-requirement");
  if (!button) return;
  const rows = elements.requirementList.querySelectorAll(".requirement-row");
  if (rows.length === 1) {
    rows[0].querySelector("input").value = "";
    return;
  }
  button.closest(".requirement-row").remove();
  renumberRequirements();
});

document.querySelectorAll(".example-chip").forEach((button) => {
  button.addEventListener("click", () => applyExample(button.dataset.example));
});

document.querySelectorAll(".quick-counts button").forEach((button) => {
  button.addEventListener("click", () => {
    elements.wordCount.value = button.dataset.count;
    syncQuickCounts();
  });
});

elements.cancelButton.addEventListener("click", cancelCurrentJob);
elements.retryButton.addEventListener("click", () => {
  closeEventStream();
  activeJobId = null;
  showOnly(elements.emptyState);
  setHeader("等待一份新的想法");
  elements.topic.focus();
});
elements.approveOutline.addEventListener("click", () => sendDecision("outline", true));
elements.rejectOutline.addEventListener("click", () => sendDecision("outline", false));
elements.approveFinal.addEventListener("click", () => sendDecision("final", true));
elements.rejectFinal.addEventListener("click", () => sendDecision("final", false));
elements.copyButton.addEventListener("click", copyMarkdown);
elements.downloadButton.addEventListener("click", downloadMarkdown);

renumberRequirements();
updateTopicCount();
syncQuickCounts();
loadHealth();
