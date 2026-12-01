import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

import main
from writing_team import WritingResult


class ApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(main.app)

    def test_health_endpoint(self) -> None:
        response = self.client.get("/healthz")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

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


if __name__ == "__main__":
    unittest.main()
