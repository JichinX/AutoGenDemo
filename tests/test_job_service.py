import json
import tempfile
import unittest
from pathlib import Path

from autogen_ext.models.replay import ReplayChatCompletionClient

from job_service import JobService, JobStore
from writing_models import WritingBrief


def _outline_json() -> str:
    return json.dumps(
        {
            "thesis": "人工确认可以减少写作方向偏差",
            "audience_takeaway": "理解可恢复工作流",
            "title_options": ["可恢复写作流程", "人机协作写作"],
            "sections": [
                {
                    "heading": "大纲确认",
                    "key_points": ["先确认方向"],
                    "target_chars": 200,
                },
                {
                    "heading": "终稿确认",
                    "key_points": ["发布前人工把关"],
                    "target_chars": 250,
                },
            ],
            "risks": [],
        },
        ensure_ascii=False,
    )


def _article() -> str:
    return (
        "# 可恢复的人机协作写作\n\n"
        + "文章说明大纲确认、GraphFlow 返工和终稿确认的实际操作。"
        * 24
    )


def _review_json() -> str:
    return json.dumps(
        {
            "approved": True,
            "final_article": _article(),
            "issues": [],
            "fact_safety_notes": [],
            "revision_instructions": [],
        },
        ensure_ascii=False,
    )


def _client(responses: list[str]) -> ReplayChatCompletionClient:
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


class JobServiceTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = JobStore(Path(self.temp_dir.name))

    async def asyncTearDown(self) -> None:
        self.temp_dir.cleanup()

    async def test_human_approval_checkpoints_and_persistence(self) -> None:
        client = _client(
            [
                _outline_json(),
                "# 初稿\n\n" + "初稿内容。" * 100,
                "# 编辑稿\n\n" + "编辑稿内容。" * 100,
                _review_json(),
            ]
        )
        service = JobService(self.store, model_client=client)

        job = await service.create_job(WritingBrief(topic="人机协作写作", word_count=700))
        job = await service.wait_until(job.job_id, {"awaiting_outline_approval"})

        self.assertIsNotNone(job.outline)
        self.assertIn("outline_agent", job.autogen_state)
        self.assertIn(
            "outline_ready",
            [event.type for event in job.events],
        )

        await service.approve_outline(job.job_id, approved=True)
        job = await service.wait_until(job.job_id, {"awaiting_final_approval"})

        self.assertTrue(job.result.approved)
        self.assertIn("team", job.autogen_state)
        self.assertEqual(job.status, "awaiting_final_approval")

        await service.approve_final(job.job_id, approved=True)
        job = await service.wait_until(job.job_id, {"completed"})
        reloaded = await JobStore(Path(self.temp_dir.name)).load(job.job_id)

        self.assertEqual(reloaded.status, "completed")
        self.assertEqual(reloaded.result.final_text, _article())
        self.assertIn(
            "job_completed",
            [event.type for event in reloaded.events],
        )

    async def test_outline_rejection_requests_revised_outline(self) -> None:
        revised_outline = json.loads(_outline_json())
        revised_outline["thesis"] = "修订后的大纲方向"
        client = _client(
            [
                _outline_json(),
                json.dumps(revised_outline, ensure_ascii=False),
            ]
        )
        service = JobService(self.store, model_client=client)

        job = await service.create_job(WritingBrief(topic="人机协作写作", word_count=700))
        job = await service.wait_until(job.job_id, {"awaiting_outline_approval"})
        await service.approve_outline(
            job.job_id,
            approved=False,
            feedback="加强风险分析",
        )
        job = await service.wait_until(job.job_id, {"awaiting_outline_approval"})

        self.assertEqual(job.outline.thesis, "修订后的大纲方向")
        self.assertEqual(job.human_feedback, "加强风险分析")
        self.assertEqual(len(client.create_calls), 2)

    async def test_event_stream_replays_persisted_events(self) -> None:
        client = _client([_outline_json()])
        service = JobService(self.store, model_client=client)
        job = await service.create_job(WritingBrief(topic="流式事件", word_count=700))
        await service.wait_until(job.job_id, {"awaiting_outline_approval"})
        await service.cancel_job(job.job_id)

        chunks = [chunk async for chunk in service.event_stream(job.job_id)]
        text = "".join(chunks)

        self.assertIn("event: workflow", text)
        self.assertIn("outline_ready", text)
        self.assertIn("job_cancelled", text)


if __name__ == "__main__":
    unittest.main()
