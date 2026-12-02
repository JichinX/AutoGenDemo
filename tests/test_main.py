import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from autogen_ext.models.replay import ReplayChatCompletionClient

import main
from job_service import JobService, JobStore
from writing_team import WritingResult


class ApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(main.app)
        self.client.__enter__()

    def tearDown(self) -> None:
        self.client.__exit__(None, None, None)

    def test_health_endpoint(self) -> None:
        response = self.client.get("/healthz")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_frontend_home_page(self) -> None:
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("WriteFlow", response.text)
        self.assertIn("/static/app.js", response.text)

    def test_frontend_assets(self) -> None:
        script = self.client.get("/static/app.js")
        stylesheet = self.client.get("/static/styles.css")

        self.assertEqual(script.status_code, 200)
        self.assertEqual(stylesheet.status_code, 200)
        self.assertIn("text/javascript", script.headers["content-type"])
        self.assertIn("text/css", stylesheet.headers["content-type"])

    @patch("main.run_writing_team", new_callable=AsyncMock)
    def test_write_endpoint(self, run_writing_team: AsyncMock) -> None:
        run_writing_team.return_value = WritingResult(
            final_text="# 最终稿件",
            approved=True,
            stop_reason="Text '[[WRITING_DONE]]' mentioned",
            transcript=[],
        )

        response = self.client.post(
            "/api/write",
            json={
                "topic": "多智能体写作",
                "audience": "开发者",
                "word_count": 800,
                "requirements": ["给出示例"],
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["final_text"], "# 最终稿件")
        run_writing_team.assert_awaited_once()

    def test_human_in_the_loop_job_api(self) -> None:
        outline = json.dumps(
            {
                "thesis": "测试论点",
                "audience_takeaway": "测试收益",
                "title_options": ["测试标题"],
                "sections": [
                    {
                        "heading": "章节",
                        "key_points": ["要点"],
                        "target_chars": 500,
                    }
                ],
                "risks": [],
            },
            ensure_ascii=False,
        )
        article = "# 最终文章\n\n" + "完整内容。" * 150
        review = json.dumps(
            {
                "approved": True,
                "final_article": article,
                "issues": [],
                "fact_safety_notes": [],
                "revision_instructions": [],
            },
            ensure_ascii=False,
        )
        model_client = ReplayChatCompletionClient(
            [
                outline,
                "# 初稿\n\n" + "初稿。" * 130,
                "# 编辑稿\n\n" + "编辑稿。" * 130,
                review,
            ],
            model_info={
                "vision": False,
                "function_calling": True,
                "json_output": True,
                "family": "unknown",
                "structured_output": True,
                "multiple_system_messages": True,
            },
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            service = JobService(
                JobStore(Path(temp_dir)),
                model_client=model_client,
            )
            with patch("main.job_service", service):
                response = self.client.post(
                    "/api/jobs",
                    json={
                        "topic": "人工确认写作",
                        "word_count": 800,
                        "requirements": ["保留测试标记"],
                    },
                )
                self.assertEqual(response.status_code, 202)
                job_id = response.json()["job_id"]

                deadline = time.time() + 5
                while time.time() < deadline:
                    job = self.client.get(f"/api/jobs/{job_id}").json()
                    if job["status"] == "awaiting_outline_approval":
                        break
                    time.sleep(0.02)
                self.assertEqual(job["outline"]["thesis"], "测试论点")

                response = self.client.post(
                    f"/api/jobs/{job_id}/outline-decision",
                    json={"approved": True, "feedback": ""},
                )
                self.assertEqual(response.status_code, 200)

                deadline = time.time() + 5
                while time.time() < deadline:
                    job = self.client.get(f"/api/jobs/{job_id}").json()
                    if job["status"] == "awaiting_final_approval":
                        break
                    time.sleep(0.02)
                self.assertEqual(job["result"]["final_text"], article)

                response = self.client.post(
                    f"/api/jobs/{job_id}/final-decision",
                    json={"approved": True, "feedback": "通过"},
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["status"], "completed")

                events = self.client.get(
                    f"/api/jobs/{job_id}/events"
                )
                self.assertEqual(events.status_code, 200)
                self.assertIn("event: workflow", events.text)
                self.assertIn("job_completed", events.text)


if __name__ == "__main__":
    unittest.main()
