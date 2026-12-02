import unittest

from evals.run_deepseek_eval import EVAL_CASES, score_case
from writing_team import AgentTurn, WritingResult


def _judgement() -> dict[str, object]:
    return {
        "requirement_following": 5,
        "structure": 5,
        "clarity": 5,
        "audience_fit": 5,
        "factual_safety": 5,
        "editorial_quality": 5,
        "most_important_problem": "无",
        "rationale": "测试",
    }


class EvalScoringTest(unittest.TestCase):
    def test_graph_flow_completion_accepts_structured_review(self) -> None:
        case = EVAL_CASES[2]
        result = WritingResult(
            final_text="# 标题\n\n" + "内容" * 350,
            approved=True,
            stop_reason="Digraph execution is complete",
            transcript=[],
            review={
                "approved": True,
                "final_article": "# 标题\n\n" + "内容" * 350,
                "issues": [],
                "fact_safety_notes": [],
                "revision_instructions": [],
            },
        )

        evaluation = score_case(case, result, _judgement())
        termination = next(
            check
            for check in evaluation["checks"]
            if check["name"] == "终止条件正确"
        )

        self.assertTrue(termination["passed"])

    def test_revision_round_does_not_fail_role_coverage(self) -> None:
        case = EVAL_CASES[1]
        turns = [
            AgentTurn(agent=agent, content="内容")
            for agent in (
                "内容策划",
                "撰写编辑",
                "文字编辑",
                "内容策划",
                "撰写编辑",
                "文字编辑",
                "质量审稿",
            )
        ]
        result = WritingResult(
            final_text="# AI 客服上线前的四道关\n\n内容",
            approved=True,
            stop_reason="Text '[[WRITING_DONE]]' mentioned",
            transcript=turns,
            outline={
                "thesis": "测试",
                "audience_takeaway": "测试",
                "title_options": ["标题"],
                "sections": [
                    {
                        "heading": "章节",
                        "key_points": ["要点"],
                        "target_chars": 100,
                    }
                ],
            },
            review={
                "approved": True,
                "final_article": "# AI 客服上线前的四道关\n\n内容",
                "issues": [],
                "fact_safety_notes": [],
                "revision_instructions": [],
            },
        )

        evaluation = score_case(case, result, _judgement())
        collaboration = next(
            check
            for check in evaluation["checks"]
            if check["name"] == "四个角色均执行"
        )

        self.assertTrue(collaboration["passed"])

    def test_length_outside_tolerance_fails(self) -> None:
        case = EVAL_CASES[0]
        result = WritingResult(
            final_text="# 标题\n\n" + "内容" * 500,
            approved=True,
            stop_reason="Text '[[WRITING_DONE]]' mentioned",
            transcript=[],
        )

        evaluation = score_case(case, result, _judgement())
        length_check = next(
            check
            for check in evaluation["checks"]
            if check["name"] == "篇幅合理"
        )

        self.assertFalse(length_check["passed"])

    def test_uncertainty_synonyms_are_accepted(self) -> None:
        case = EVAL_CASES[2]
        result = WritingResult(
            final_text=(
                "# 标题\n\n"
                "任务自动化、岗位重组和能力变化都会影响结果。\n\n"
                "无法断言大多数岗位会或不会消失，不同行业差异可能很大；"
                "不宜给出确定预测，也不保证单一技能长期稳定。\n\n"
                "个人应持续观察任务变化并学习。"
            ),
            approved=True,
            stop_reason="Text '[[WRITING_DONE]]' mentioned",
            transcript=[],
        )

        evaluation = score_case(case, result, _judgement())
        uncertainty_check = next(
            check
            for check in evaluation["checks"]
            if check["name"] == "结论表达不确定性"
        )

        self.assertTrue(uncertainty_check["passed"])


if __name__ == "__main__":
    unittest.main()
