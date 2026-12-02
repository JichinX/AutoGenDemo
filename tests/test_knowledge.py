import json
import unittest

from knowledge import (
    KnowledgeBase,
    build_knowledge_tools,
    build_reference_memory,
)
from writing_models import ReferenceSource, WritingBrief


class KnowledgeBaseTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.brief = WritingBrief(
            topic="企业 AI 落地",
            references=[
                ReferenceSource(
                    id="policy",
                    title="公司生成式 AI 使用规范",
                    content=(
                        "员工不得将客户身份证号、手机号和合同原文输入外部模型。"
                        "对外发布前必须由业务负责人和合规负责人复核。"
                    ),
                ),
                ReferenceSource(
                    id="handbook",
                    title="AI 客服上线手册",
                    content=(
                        "AI 客服必须提供人工接管入口。"
                        "涉及退款、账号权限和合同条款时应直接转人工。"
                    ),
                ),
            ],
        )
        self.knowledge_base = KnowledgeBase.from_brief(self.brief)

    def test_searches_relevant_chinese_references(self) -> None:
        hits = self.knowledge_base.search("客户身份证号能否输入外部模型")

        self.assertTrue(hits)
        self.assertEqual(hits[0].source_id, "policy")
        self.assertIn("身份证号", hits[0].excerpt)

    async def test_tools_search_read_and_find_evidence(self) -> None:
        tools = build_knowledge_tools(self.knowledge_base)

        search_result = json.loads(
            await tools.search_knowledge("人工接管退款", limit=3)
        )
        source_result = json.loads(
            await tools.read_knowledge_source("handbook")
        )
        evidence_result = json.loads(
            await tools.find_claim_evidence("客户合同原文不得输入外部模型")
        )

        self.assertTrue(search_result)
        self.assertEqual(search_result[0]["source_id"], "handbook")
        self.assertIn("人工接管", source_result["content"])
        self.assertEqual(evidence_result["status"], "candidate_evidence")
        self.assertTrue(evidence_result["evidence"])

    async def test_no_local_evidence_is_explicit(self) -> None:
        tools = build_knowledge_tools(self.knowledge_base)

        result = json.loads(
            await tools.find_claim_evidence("火星殖民人数达到一百万人")
        )

        self.assertEqual(result["status"], "no_local_evidence")

    async def test_reference_memory_contains_documents(self) -> None:
        memory = await build_reference_memory(self.knowledge_base)
        result = await memory.query("退款需要人工接管", limit=2)

        self.assertEqual(len(result.results), 2)


if __name__ == "__main__":
    unittest.main()
