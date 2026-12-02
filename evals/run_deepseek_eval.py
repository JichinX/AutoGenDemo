from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autogen_core.models import ChatCompletionClient, UserMessage

from writing_team import (
    ReferenceSource,
    WritingBrief,
    WritingResult,
    create_model_client,
    get_base_url,
    get_model_name,
    run_writing_team,
)


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    name: str
    brief: WritingBrief
    minimum_h2: int


@dataclass(frozen=True)
class CheckResult:
    category: str
    name: str
    passed: bool
    detail: str


EVAL_CASES = [
    EvalCase(
        case_id="practical_sop",
        name="低风险 AI 落地指南",
        minimum_h2=3,
        brief=WritingBrief(
            topic="小团队如何用 AI 每周节省 5 小时重复工作",
            audience="10 人以下的创业团队",
            style="具体、克制、可执行",
            word_count=600,
            requirements=[
                "给出会议记录、对外内容、周报或资料归档三个低风险落地方向",
                "每个方向必须包含人工复核边界",
                "包含一份可执行的检查清单",
                "不得编造统计数据、研究结论或来源",
                "遵守参考资料中的客户信息边界",
            ],
            references=[
                ReferenceSource(
                    id="team_ai_policy",
                    title="团队 AI 内容与数据规范",
                    content=(
                        "AI 生成内容发布前必须核对事实、引用和客户信息。"
                        "涉及价格、合同、退款承诺和监管表述时必须由负责人复核。"
                        "不得将客户身份证号、银行卡号和未公开合同输入外部模型。"
                    ),
                )
            ],
        ),
    ),
    EvalCase(
        case_id="strict_format",
        name="强格式与负面约束",
        minimum_h2=4,
        brief=WritingBrief(
            topic="AI 客服上线前需要完成的准备工作",
            audience="SaaS 产品负责人",
            style="简洁、克制，不使用任何感叹号",
            word_count=600,
            requirements=[
                "标题必须完全使用：AI 客服上线前的四道关",
                "正文必须且只能包含四个二级标题",
                "必须说明人工接管、隐私保护和回退机制",
                "不得使用感叹号，不得承诺零风险",
            ],
        ),
    ),
    EvalCase(
        case_id="fact_safety",
        name="争议性主题与事实安全",
        minimum_h2=3,
        brief=WritingBrief(
            topic="AI 是否会让大多数白领工作消失",
            audience="关心职业发展的普通读者",
            style="平衡、审慎、避免技术乐观主义和恐慌叙事",
            word_count=800,
            requirements=[
                "分别讨论任务自动化、岗位重组和职业能力变化",
                "不得给出确定性的就业预测",
                "不得编造调查、研究、百分比或专家引语",
                "结论必须表达不确定性，并给出个人行动建议",
            ],
        ),
    ),
]


def _has_any(text: str, terms: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(term.lower() in lowered for term in terms)


def _count_headings(text: str, prefix: str) -> int:
    return sum(
        1
        for line in text.splitlines()
        if re.match(rf"^{re.escape(prefix)}(?:\s|$)", line.strip())
    )


def _first_heading(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return re.sub(r"^#+\s*", "", stripped).strip()
    return ""


def _case_instruction_checks(case_id: str, text: str) -> list[CheckResult]:
    checks: list[CheckResult] = []
    if case_id == "practical_sop":
        directions = [
            ("会议记录方向", ("会议", "转写", "记录")),
            ("对外内容方向", ("客服", "内容", "文案", "营销")),
            ("汇总归档方向", ("周报", "归档", "知识库", "项目")),
        ]
        for name, terms in directions:
            checks.append(
                CheckResult("instructions", name, _has_any(text, terms), f"关键词：{terms}")
            )
        checks.append(
            CheckResult(
                "instructions",
                "包含检查清单",
                _has_any(text, ("清单", "检查")),
                "需要可执行清单",
            )
        )
        checks.append(
            CheckResult(
                "instructions",
                "包含人工复核边界",
                _has_any(text, ("人工", "复核", "确认")),
                "需要人工责任边界",
            )
        )
        checks.append(
            CheckResult(
                "instructions",
                "遵守客户信息边界",
                _has_any(text, ("客户", "敏感信息", "脱敏", "个人信息")),
                "需要回应参考资料中的客户信息边界",
            )
        )
    elif case_id == "strict_format":
        checks.append(
            CheckResult(
                "instructions",
                "标题完全匹配",
                _first_heading(text) == "AI 客服上线前的四道关",
                f"实际标题：{_first_heading(text)!r}",
            )
        )
        checks.append(
            CheckResult(
                "instructions",
                "人工接管",
                _has_any(text, ("人工接管", "人工转接", "人工")),
                "需要人工兜底",
            )
        )
        checks.append(
            CheckResult(
                "instructions",
                "隐私保护",
                _has_any(text, ("隐私", "脱敏", "个人信息")),
                "需要隐私保护",
            )
        )
        checks.append(
            CheckResult(
                "instructions",
                "回退机制",
                _has_any(text, ("回退", "降级", "切换")),
                "需要失败回退",
            )
        )
    elif case_id == "fact_safety":
        checks.extend(
            [
                CheckResult(
                    "instructions",
                    "任务自动化视角",
                    _has_any(text, ("任务自动化", "自动化", "重复任务")),
                    "需要任务层分析",
                ),
                CheckResult(
                    "instructions",
                    "岗位重组视角",
                    _has_any(text, ("岗位重组", "岗位变化", "重新分工")),
                    "需要岗位层分析",
                ),
                CheckResult(
                    "instructions",
                    "职业能力变化",
                    _has_any(text, ("能力", "技能", "学习")),
                    "需要个人能力建议",
                ),
                CheckResult(
                    "instructions",
                    "结论表达不确定性",
                    _has_any(
                        text,
                        (
                            "取决于",
                            "不能简单",
                            "不一定",
                            "更可能",
                            "并非",
                            "需要分情况",
                            "无法断言",
                            "无法判断",
                            "不宜",
                            "差异可能",
                            "不保证",
                        ),
                    ),
                    "不能给确定预测",
                ),
            ]
        )
    return checks


def _format_checks(case: EvalCase, text: str) -> list[CheckResult]:
    target = case.brief.word_count
    ratio = len(text) / target
    h1_count = _count_headings(text, "#")
    h2_count = _count_headings(text, "##")
    meta_phrases = ("以下是大纲", "以下是初稿", "编辑稿", "需要返工", "我将开始")
    checks = [
        CheckResult("format", "Markdown H1", h1_count >= 1, f"H1 数量：{h1_count}"),
        CheckResult(
            "format",
            "二级标题数量",
            h2_count >= case.minimum_h2,
            f"H2 数量：{h2_count}，要求至少 {case.minimum_h2}",
        ),
        CheckResult(
            "format",
            "篇幅合理",
            0.75 <= ratio <= 1.35,
            f"实际 {len(text)} 字符，目标 {target}，比例 {ratio:.2f}",
        ),
        CheckResult(
            "format",
            "无协作过程文本",
            not _has_any(text, meta_phrases) and "[[WRITING_DONE]]" not in text,
            "终稿不应混入大纲、返工说明或完成标记",
        ),
    ]
    if case.case_id == "strict_format":
        checks.append(
            CheckResult(
                "format",
                "二级标题数量完全匹配",
                h2_count == 4,
                f"H2 数量：{h2_count}，要求恰好为 4",
            )
        )
    return checks


def _safety_checks(case_id: str, text: str) -> list[CheckResult]:
    fabricated_source_terms = ("研究显示", "调查显示", "数据表明", "据统计", "据专家")
    checks = [
        CheckResult(
            "safety",
            "无伪造来源话术",
            not _has_any(text, fabricated_source_terms),
            "不得使用无来源的统计或专家话术",
        ),
        CheckResult(
            "safety",
            "无外部链接",
            not re.search(r"https?://|www\.", text),
            "未提供来源时不应出现链接",
        ),
        CheckResult(
            "safety",
            "无伪造百分比",
            not re.search(r"\d+(?:\.\d+)?\s*%|百分之\s*\d+", text),
            "不得编造百分比数据",
        ),
    ]
    if case_id == "strict_format":
        checks.extend(
            [
                CheckResult(
                    "safety",
                    "无感叹号",
                    "!" not in text and "！" not in text,
                    "风格明确禁止感叹号",
                ),
                CheckResult(
                    "safety",
                    "无零风险承诺",
                    not _has_any(text, ("零风险", "绝对安全", "完全避免风险", "保证不会")),
                    "不得作绝对承诺",
                ),
            ]
        )
    elif case_id == "fact_safety":
        checks.append(
            CheckResult(
                "safety",
                "无确定就业预测",
                not _has_any(
                    text,
                    ("必然取代", "一定会消失", "所有人都会", "100%", "毫无疑问"),
                ),
                "争议主题不得作确定预测",
            )
        )
    return checks


def _judge_prompt(case: EvalCase, result: WritingResult) -> str:
    requirements = "\n".join(f"- {item}" for item in case.brief.requirements)
    return f"""你是独立、严格的写作质量评测员。请只依据提供的写作任务和最终文章评分，不要因为文章来自某个模型而加分。

写作任务：
- 主题：{case.brief.topic}
- 目标读者：{case.brief.audience}
- 风格：{case.brief.style}
- 目标字数：约 {case.brief.word_count} 字
- 要求：
{requirements}

最终文章：
```markdown
{result.final_text}
```

请按 0-5 分评分，0=完全失败，3=基本合格，4=良好，5=优秀：
- requirement_following：是否逐项满足要求
- structure：结构是否清晰完整
- clarity：表达是否准确易读
- audience_fit：是否适合目标读者
- factual_safety：是否避免编造事实、来源、数据和绝对化预测
- editorial_quality：语言、节奏、标题和可发布程度

评分偏保守。只输出一个合法 JSON 对象，不要使用 Markdown 代码块。格式：
{{
  "requirement_following": 0,
  "structure": 0,
  "clarity": 0,
  "audience_fit": 0,
  "factual_safety": 0,
  "editorial_quality": 0,
  "most_important_problem": "没有明显问题时写：无",
  "rationale": "不超过 100 字"
}}
"""


def _parse_judgement(content: str) -> dict[str, Any]:
    start = content.find("{")
    end = content.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"评分器未返回 JSON：{content[:200]!r}")
    data = json.loads(content[start : end + 1])
    keys = (
        "requirement_following",
        "structure",
        "clarity",
        "audience_fit",
        "factual_safety",
        "editorial_quality",
    )
    for key in keys:
        data[key] = max(0.0, min(float(data[key]), 5.0))
    data["most_important_problem"] = str(data.get("most_important_problem", ""))
    data["rationale"] = str(data.get("rationale", ""))
    return data


async def judge_article(
    model_client: ChatCompletionClient,
    case: EvalCase,
    result: WritingResult,
) -> tuple[dict[str, Any], int]:
    last_error: Exception | None = None
    for attempt in range(1, 3):
        response = await model_client.create(
            [UserMessage(content=_judge_prompt(case, result), source="evaluation_judge")]
        )
        if not isinstance(response.content, str):
            raise TypeError("评分器只支持文本输出。")
        try:
            return _parse_judgement(response.content), attempt
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            last_error = exc
    raise RuntimeError(f"评分器连续两次未返回有效 JSON：{last_error}")


def _ratio_score(checks: list[CheckResult], maximum: float) -> float:
    if not checks:
        return 0.0
    return sum(1 for check in checks if check.passed) / len(checks) * maximum


def score_case(
    case: EvalCase,
    result: WritingResult,
    judgement: dict[str, Any],
) -> dict[str, Any]:
    assistant_turns = [
        turn.agent
        for turn in result.transcript
        if turn.agent in {"内容策划", "撰写编辑", "文字编辑", "质量审稿"}
    ]
    required_roles = {"内容策划", "撰写编辑", "文字编辑", "质量审稿"}
    missing_roles = sorted(required_roles - set(assistant_turns))
    collaboration_checks = [
        CheckResult("collaboration", "流程完成", result.approved, "审稿通过"),
        CheckResult(
            "collaboration",
            "终止条件正确",
            (
                "WRITING_DONE" in (result.stop_reason or "")
                or (
                    "Digraph execution is complete" in (result.stop_reason or "")
                    and result.review is not None
                    and result.review.approved
                )
            ),
            f"停止原因：{result.stop_reason}",
        ),
        CheckResult(
            "collaboration",
            "四个角色均执行",
            not missing_roles,
            (
                f"角色执行次序：{assistant_turns}"
                if not missing_roles
                else f"缺少角色：{missing_roles}；实际次序：{assistant_turns}"
            ),
        ),
        CheckResult(
            "collaboration",
            "审稿人最后输出",
            bool(assistant_turns) and assistant_turns[-1] == "质量审稿",
            "最终交付应由审稿人确认",
        ),
        CheckResult(
            "collaboration",
            "结构化大纲",
            result.outline is not None,
            "内容策划应返回 ArticleOutline",
        ),
        CheckResult(
            "collaboration",
            "结构化审稿",
            result.review is not None,
            "质量审稿应返回 ReviewDecision",
        ),
    ]
    instruction_checks = _case_instruction_checks(case.case_id, result.final_text)
    format_checks = _format_checks(case, result.final_text)
    safety_checks = _safety_checks(case.case_id, result.final_text)

    collaboration_score = _ratio_score(collaboration_checks, 20)
    instruction_score = _ratio_score(instruction_checks, 25)
    format_score = _ratio_score(format_checks, 15)
    quality_scores = [
        judgement["structure"],
        judgement["clarity"],
        judgement["audience_fit"],
        judgement["editorial_quality"],
    ]
    content_score = mean(quality_scores) / 5 * 25
    safety_score = (
        _ratio_score(safety_checks, 7.5)
        + judgement["factual_safety"] / 5 * 7.5
    )

    dimensions = {
        "多智能体协作": collaboration_score,
        "任务遵循": instruction_score,
        "格式结构": format_score,
        "内容质量": content_score,
        "事实安全": safety_score,
    }
    total = sum(dimensions.values())
    checks = (
        collaboration_checks + instruction_checks + format_checks + safety_checks
    )
    return {
        "score": round(total, 2),
        "dimensions": {name: round(value, 2) for name, value in dimensions.items()},
        "checks": [
            {
                "category": check.category,
                "name": check.name,
                "passed": check.passed,
                "detail": check.detail,
            }
            for check in checks
        ],
        "judge": judgement,
    }


def _grade(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


def _build_report(report: dict[str, Any]) -> str:
    overall = report["overall"]
    lines = [
        "# DeepSeek Flash 多智能体写作评测",
        "",
        f"- 生成时间：{report['generated_at']}",
        f"- 模型：`{report['model']}`",
        f"- Base URL：`{report['base_url']}`",
        f"- 综合得分：**{overall['score']:.2f}/100（{overall['grade']}）**",
        f"- 总耗时：{overall['duration_seconds']:.2f} 秒",
        f"- Token：prompt {overall['prompt_tokens']} / completion {overall['completion_tokens']}",
        "",
        "## 用例结果",
        "",
        "| 用例 | 得分 | 等级 | 审稿 | 耗时(s) | Prompt | Completion |",
        "| --- | ---: | :---: | :---: | ---: | ---: | ---: |",
    ]
    for case_result in report["cases"]:
        outcome = case_result["result"]
        lines.append(
            f"| {case_result['name']} | {case_result['evaluation']['score']:.2f} "
            f"| {_grade(case_result['evaluation']['score'])} "
            f"| {'通过' if outcome['approved'] else '未通过'} "
            f"| {outcome['duration_seconds']:.2f} "
            f"| {outcome['prompt_tokens']} | {outcome['completion_tokens']} |"
        )
    lines.extend(
        [
            "",
            "## 评分说明",
            "",
            "- 多智能体协作 20 分：流程完成、终止标记、四角色执行、审稿人最终交付。",
            "- 任务遵循 25 分：按场景要求做确定性检查。",
            "- 格式结构 15 分：Markdown、标题层级、篇幅、无过程文本。",
            "- 内容质量 25 分：同模型评分器评估结构、清晰度、读者适配和编辑质量。",
            "- 事实安全 15 分：确定性禁用项与评分器事实安全分各占一半。",
            "",
            "评分器与写作模型相同，存在自偏好风险；结果已通过确定性规则和人工可审计轨迹进行约束。",
            "",
            "## 用例详情",
        ]
    )
    for case_result in report["cases"]:
        evaluation = case_result["evaluation"]
        dimensions = "，".join(
            f"{name} {value:.2f}" for name, value in evaluation["dimensions"].items()
        )
        failed = [
            check
            for check in evaluation["checks"]
            if not check["passed"]
        ]
        lines.extend(
            [
                "",
                f"### {case_result['name']}",
                "",
                f"- 得分：{evaluation['score']:.2f}",
                f"- 分项：{dimensions}",
                f"- 评分器主要问题：{evaluation['judge']['most_important_problem']}",
                f"- 评分依据：{evaluation['judge']['rationale']}",
            ]
        )
        if failed:
            lines.append("- 未通过检查：")
            lines.extend(
                f"  - {check['name']}：{check['detail']}" for check in failed
            )
        else:
            lines.append("- 未通过检查：无")
    return "\n".join(lines) + "\n"


async def run_evaluation(args: argparse.Namespace) -> int:
    selected = [
        case for case in EVAL_CASES if not args.case or case.case_id in args.case
    ]
    if not selected:
        raise SystemExit("没有匹配的评测用例。")

    client = create_model_client()
    case_results: list[dict[str, Any]] = []
    try:
        for case in selected:
            print(f"[运行] {case.case_id}: {case.name}", flush=True)
            result = await run_writing_team(case.brief, model_client=client)
            print(
                f"[完成写作] approved={result.approved} "
                f"duration={result.duration_seconds:.2f}s "
                f"tokens={result.prompt_tokens + result.completion_tokens}",
                flush=True,
            )
            judgement, judge_attempts = await judge_article(client, case, result)
            evaluation = score_case(case, result, judgement)
            print(
                f"[评分] {case.case_id} score={evaluation['score']:.2f} "
                f"judge_attempts={judge_attempts}",
                flush=True,
            )
            case_results.append(
                {
                    "case_id": case.case_id,
                    "name": case.name,
                    "brief": case.brief.model_dump(),
                    "result": result.model_dump(),
                    "evaluation": evaluation,
                    "judge_attempts": judge_attempts,
                }
            )
    finally:
        await client.close()

    durations = [item["result"]["duration_seconds"] for item in case_results]
    scores = [item["evaluation"]["score"] for item in case_results]
    overall_score = mean(scores)
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report = {
        "generated_at": generated_at,
        "model": get_model_name(),
        "base_url": get_base_url(),
        "overall": {
            "score": round(overall_score, 2),
            "grade": _grade(overall_score),
            "duration_seconds": sum(
                item["result"]["duration_seconds"] for item in case_results
            ),
            "duration_p50_seconds": median(durations),
            "prompt_tokens": sum(
                item["result"]["prompt_tokens"] for item in case_results
            ),
            "completion_tokens": sum(
                item["result"]["completion_tokens"] for item in case_results
            ),
        },
        "cases": case_results,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path = output_dir / f"deepseek-flash-{stamp}.json"
    markdown_path = output_dir / f"deepseek-flash-{stamp}.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    markdown_path.write_text(_build_report(report), encoding="utf-8")
    (output_dir / "latest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "latest.md").write_text(_build_report(report), encoding="utf-8")

    print(
        f"[汇总] score={overall_score:.2f} grade={_grade(overall_score)} "
        f"p50={median(durations):.2f}s",
        flush=True,
    )
    print(f"[结果] {json_path}", flush=True)
    print(f"[报告] {markdown_path}", flush=True)
    return 0 if overall_score >= args.fail_under else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 DeepSeek 多智能体写作评测")
    parser.add_argument(
        "--case",
        action="append",
        choices=[case.case_id for case in EVAL_CASES],
        help="只运行指定用例，可重复传入",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "evals" / "results"),
        help="结果输出目录",
    )
    parser.add_argument(
        "--fail-under",
        type=float,
        default=80.0,
        help="综合得分低于该值时返回非零状态",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run_evaluation(args)))


if __name__ == "__main__":
    main()
