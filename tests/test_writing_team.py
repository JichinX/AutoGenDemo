import json
import unittest

from autogen_ext.models.replay import ReplayChatCompletionClient
from autogen_core import FunctionCall
from autogen_agentchat.messages import ToolCallRequestEvent

from writing_team import WritingBrief, _emit_agent_stream_item, run_writing_team


def _replay_client(responses: list[str]) -> ReplayChatCompletionClient:
    return ReplayChatCompletionClient(
        responses,
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "family": "unknown",
            "structured_output": True,
            "multiple_system_messages": True,
        },
    )


def _outline_json() -> str:
    return json.dumps(
        {
            "thesis": "多智能体写作需要清晰分工",
            "audience_takeaway": "理解 GraphFlow 的顺序与返工路径",
            "title_options": ["多智能体写作实践", "从策划到审稿"],
            "sections": [
                {
                    "heading": "问题",
                    "key_points": ["说明单智能体的局限"],
                    "target_chars": 200,
                },
                {
                    "heading": "方法",
                    "key_points": ["说明多阶段协作"],
                    "target_chars": 250,
                },
            ],
            "risks": ["不得编造测试数据"],
        },
        ensure_ascii=False,
    )


def _edited_article(title: str = "编辑稿") -> str:
    return (
        f"# {title}\n\n"
        + "这是经过编辑的完整文章，保留关键观点并压缩重复内容。" * 20
    )


def _final_article() -> str:
    return (
        "# 最终稿\n\n"
        + "这是通过结构化审稿的最终文章，结构完整并给出清晰行动。" * 19
    )


def _review_json(
    *,
    approved: bool,
    final_article: str = "",
    issues: list[str] | None = None,
) -> str:
    return json.dumps(
        {
            "approved": approved,
            "final_article": final_article,
            "issues": issues or [],
            "fact_safety_notes": [],
            "revision_instructions": issues or [],
        },
        ensure_ascii=False,
    )


class WritingTeamTest(unittest.IsolatedAsyncioTestCase):
    async def test_tool_request_event_is_serialized(self) -> None:
        captured: list[tuple[str, str, dict[str, object]]] = []

        async def capture(event_type, message, data):
            captured.append((event_type, message, data))

        await _emit_agent_stream_item(
            ToolCallRequestEvent(
                source="writer_agent",
                content=[
                    FunctionCall(
                        id="call-1",
                        name="search_knowledge",
                        arguments='{"query":"审核"}',
                    )
                ],
            ),
            capture,
        )

        self.assertEqual(captured[0][0], "tool_event")
        self.assertEqual(captured[0][2]["calls"][0]["name"], "search_knowledge")

    async def test_graph_flow_runs_structured_pipeline(self) -> None:
        final_article = _final_article()
        client = _replay_client(
            [
                _outline_json(),
                "# 初稿\n\n" + "初稿内容。" * 100,
                _edited_article(),
                _review_json(approved=True, final_article=final_article),
            ]
        )

        result = await run_writing_team(
            WritingBrief(topic="多智能体写作", word_count=500),
            model_client=client,
        )

        self.assertTrue(result.approved)
        self.assertEqual(result.final_text, final_article)
        self.assertEqual(result.outline.thesis, "多智能体写作需要清晰分工")
        self.assertTrue(result.review.approved)
        self.assertIn("成稿输出", [turn.agent for turn in result.transcript])
        self.assertEqual(len(client.create_calls), 4)

    async def test_graph_flow_revisions_after_rejected_review(self) -> None:
        overlong = (
            "# 超长编辑稿\n\n"
            + "这是一段需要被压缩的重复内容，用于验证 GraphFlow 返工。" * 35
        )
        final_article = _final_article()
        client = _replay_client(
            [
                _outline_json(),
                "# 初稿\n\n" + "初稿内容。" * 100,
                overlong,
                _review_json(
                    approved=False,
                    issues=["当前稿超过目标字数，请压缩到允许范围"],
                ),
                _edited_article(),
                _review_json(approved=True, final_article=final_article),
            ]
        )

        result = await run_writing_team(
            WritingBrief(topic="多智能体写作", word_count=500),
            model_client=client,
        )

        self.assertTrue(result.approved)
        self.assertEqual(result.final_text, final_article)
        self.assertEqual(
            [turn.agent for turn in result.transcript].count("文字编辑"),
            2,
        )
        self.assertEqual(len(client.create_calls), 6)

    async def test_invalid_structured_outline_is_retried(self) -> None:
        final_article = _final_article()
        client = _replay_client(
            [
                "这不是合法 JSON",
                _outline_json(),
                "# 初稿\n\n" + "初稿内容。" * 100,
                _edited_article(),
                _review_json(approved=True, final_article=final_article),
            ]
        )

        result = await run_writing_team(
            WritingBrief(topic="多智能体写作", word_count=500),
            model_client=client,
        )

        self.assertTrue(result.approved)
        self.assertEqual(result.outline.sections[0].target_chars, 200)
        self.assertEqual(len(client.create_calls), 5)

    async def test_empty_editor_response_is_retried(self) -> None:
        final_article = _final_article()
        client = _replay_client(
            [
                _outline_json(),
                "# 初稿\n\n" + "初稿内容。" * 100,
                "",
                _edited_article(),
                _review_json(approved=True, final_article=final_article),
            ]
        )

        result = await run_writing_team(
            WritingBrief(topic="多智能体写作", word_count=500),
            model_client=client,
        )

        self.assertTrue(result.approved)
        self.assertIn("文字编辑", [turn.agent for turn in result.transcript])
        self.assertEqual(len(client.create_calls), 5)

    async def test_placeholder_review_returns_to_editor(self) -> None:
        placeholder_article = _edited_article() + "\n\n具体条款[待核验]。"
        final_article = _final_article()
        client = _replay_client(
            [
                _outline_json(),
                "# 初稿\n\n" + "初稿内容。" * 100,
                placeholder_article,
                _review_json(
                    approved=True,
                    final_article=placeholder_article,
                ),
                _edited_article(),
                _review_json(approved=True, final_article=final_article),
            ]
        )

        result = await run_writing_team(
            WritingBrief(topic="多智能体写作", word_count=500),
            model_client=client,
        )

        self.assertTrue(result.approved)
        self.assertNotIn("[待核验]", result.final_text)
        self.assertEqual(
            [turn.agent for turn in result.transcript].count("文字编辑"),
            2,
        )
        self.assertEqual(len(client.create_calls), 6)


if __name__ == "__main__":
    unittest.main()
