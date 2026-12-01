import unittest

from autogen_ext.models.replay import ReplayChatCompletionClient

from writing_team import DONE_MARKER, WritingBrief, run_writing_team


def _edited_article(title: str = "编辑稿") -> str:
    return (
        f"# {title}\n\n"
        + "这是经过编辑的完整文章，保留关键观点并压缩重复内容。" * 20
    )


def _final_article() -> str:
    return (
        "# 最终稿\n\n"
        + "这是通过审稿的最终文章，结构完整并给出清晰行动。" * 18
    )


class WritingTeamTest(unittest.IsolatedAsyncioTestCase):
    async def test_writing_team_runs_all_roles(self) -> None:
        client = ReplayChatCompletionClient(
            [
                "# 大纲\n\n1. 问题\n2. 方法\n3. 结论",
                "# 初稿\n\n这是一篇完整初稿。",
                _edited_article(),
                f"{_final_article()}\n\n{DONE_MARKER}",
            ]
        )

        result = await run_writing_team(
            WritingBrief(topic="多智能体写作", word_count=500),
            model_client=client,
        )

        self.assertTrue(result.approved)
        self.assertEqual(
            result.final_text,
            _final_article(),
        )
        self.assertEqual(
            [turn.agent for turn in result.transcript],
            ["用户任务", "内容策划", "撰写编辑", "文字编辑", "质量审稿"],
        )
        self.assertEqual(len(client.create_calls), 4)

    async def test_empty_editor_output_is_retried(self) -> None:
        client = ReplayChatCompletionClient(
            [
                "# 大纲\n\n1. 问题\n2. 方法\n3. 结论",
                "# 初稿\n\n这是一篇完整初稿。",
                "",
                _edited_article(),
                f"{_final_article()}\n\n{DONE_MARKER}",
            ]
        )

        result = await run_writing_team(
            WritingBrief(topic="多智能体写作", word_count=500),
            model_client=client,
        )

        self.assertTrue(result.approved)
        self.assertIn("文字编辑", [turn.agent for turn in result.transcript])
        self.assertEqual(len(client.create_calls), 5)

    async def test_repeated_empty_editor_output_uses_fallback(self) -> None:
        client = ReplayChatCompletionClient(
            [
                "# 大纲\n\n1. 问题\n2. 方法\n3. 结论",
                "# 初稿\n\n这是一篇完整初稿。",
                "",
                "",
                _edited_article(),
                f"{_final_article()}\n\n{DONE_MARKER}",
            ]
        )

        result = await run_writing_team(
            WritingBrief(topic="多智能体写作", word_count=500),
            model_client=client,
        )

        self.assertTrue(result.approved)
        self.assertEqual(len(client.create_calls), 6)

    async def test_overlong_editor_output_is_corrected(self) -> None:
        overlong = (
            "# 超长编辑稿\n\n"
            + "这是一段需要被压缩的重复内容，用于验证字数门禁。" * 35
        )
        client = ReplayChatCompletionClient(
            [
                "# 大纲\n\n1. 问题\n2. 方法\n3. 结论",
                "# 初稿\n\n这是一篇完整初稿。",
                overlong,
                _edited_article(),
                f"{_final_article()}\n\n{DONE_MARKER}",
            ]
        )

        result = await run_writing_team(
            WritingBrief(topic="多智能体写作", word_count=500),
            model_client=client,
        )

        self.assertTrue(result.approved)
        self.assertEqual(
            [turn.agent for turn in result.transcript].count("文字编辑"),
            2,
        )
        self.assertEqual(len(client.create_calls), 5)

    async def test_placeholder_prevents_approval_and_is_revised(self) -> None:
        placeholder_article = _edited_article() + "\n\n具体条款[待核验]。"
        client = ReplayChatCompletionClient(
            [
                "# 大纲\n\n1. 问题\n2. 方法\n3. 结论",
                "# 初稿\n\n这是一篇完整初稿。",
                placeholder_article,
                f"{placeholder_article}\n\n{DONE_MARKER}",
                _edited_article(),
                f"{_final_article()}\n\n{DONE_MARKER}",
            ]
        )

        result = await run_writing_team(
            WritingBrief(topic="多智能体写作", word_count=500),
            model_client=client,
        )

        self.assertTrue(result.approved)
        self.assertNotIn("[待核验]", result.final_text)
        self.assertEqual(len(client.create_calls), 6)


if __name__ == "__main__":
    unittest.main()
