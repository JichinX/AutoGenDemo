from __future__ import annotations

import json
import re
from dataclasses import dataclass

from autogen_core.memory import ListMemory, MemoryContent, MemoryMimeType
from pydantic import BaseModel

from writing_models import ReferenceSource, WritingBrief


class KnowledgeHit(BaseModel):
    """一次资料检索结果。"""

    source_id: str
    title: str
    excerpt: str
    score: float
    url: str | None = None


@dataclass(frozen=True)
class ToolBundle:
    """绑定到某一组参考资料的工具集合。"""

    search_knowledge: object
    read_knowledge_source: object
    find_claim_evidence: object

    @property
    def all(self) -> list[object]:
        return [
            self.search_knowledge,
            self.read_knowledge_source,
            self.find_claim_evidence,
        ]


def _cjk_terms(text: str) -> set[str]:
    normalized = text.lower()
    ascii_terms = set(re.findall(r"[a-z0-9][a-z0-9_-]+", normalized))
    cjk_sequences = re.findall(r"[\u4e00-\u9fff]+", normalized)
    cjk_terms: set[str] = set()
    for sequence in cjk_sequences:
        if len(sequence) == 1:
            cjk_terms.add(sequence)
            continue
        cjk_terms.update(sequence[index : index + 2] for index in range(len(sequence) - 1))
    return ascii_terms | cjk_terms


def _excerpt(content: str, query: str, max_chars: int = 360) -> str:
    if len(content) <= max_chars:
        return content
    positions = [content.lower().find(term) for term in _cjk_terms(query)]
    positions = [position for position in positions if position >= 0]
    center = min(positions) if positions else 0
    start = max(0, center - max_chars // 3)
    end = min(len(content), start + max_chars)
    prefix = "…" if start else ""
    suffix = "…" if end < len(content) else ""
    return f"{prefix}{content[start:end]}{suffix}"


class KnowledgeBase:
    """轻量本地检索，支持用户资料和项目知识文档。"""

    def __init__(self, documents: list[ReferenceSource] | None = None) -> None:
        self._documents: dict[str, ReferenceSource] = {}
        for document in documents or []:
            self.add(document)

    @classmethod
    def from_brief(cls, brief: WritingBrief) -> KnowledgeBase:
        return cls(brief.references)

    def add(self, document: ReferenceSource) -> None:
        source_id = document.id.strip() or f"reference_{len(self._documents) + 1}"
        unique_id = source_id
        suffix = 2
        while unique_id in self._documents:
            unique_id = f"{source_id}_{suffix}"
            suffix += 1
        self._documents[unique_id] = document.model_copy(update={"id": unique_id})

    @property
    def documents(self) -> list[ReferenceSource]:
        return list(self._documents.values())

    def search(self, query: str, limit: int = 3) -> list[KnowledgeHit]:
        query_terms = _cjk_terms(query)
        if not query_terms:
            return []
        hits: list[KnowledgeHit] = []
        for document in self._documents.values():
            content_terms = _cjk_terms(f"{document.title}\n{document.content}")
            overlap = len(query_terms & content_terms)
            if overlap == 0:
                continue
            title_overlap = len(query_terms & _cjk_terms(document.title))
            score = overlap / len(query_terms) + title_overlap * 0.35
            hits.append(
                KnowledgeHit(
                    source_id=document.id,
                    title=document.title,
                    excerpt=_excerpt(document.content, query),
                    score=round(score, 4),
                    url=document.url,
                )
            )
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:limit]

    def get(self, source_id: str) -> ReferenceSource | None:
        return self._documents.get(source_id)


async def build_reference_memory(knowledge_base: KnowledgeBase) -> ListMemory:
    memory = ListMemory(name="reference_memory")
    for document in knowledge_base.documents:
        metadata = {"source_id": document.id, "title": document.title}
        if document.url:
            metadata["url"] = document.url
        await memory.add(
            MemoryContent(
                content=document.content,
                mime_type=MemoryMimeType.MARKDOWN,
                metadata=metadata,
            )
        )
    return memory


def build_knowledge_tools(knowledge_base: KnowledgeBase) -> ToolBundle:
    """创建可供 AssistantAgent 调用的资料检索工具。"""

    async def search_knowledge(query: str, limit: int = 3) -> str:
        """检索用户提供的参考资料，返回匹配来源、摘要和相关性分数。"""

        hits = knowledge_base.search(query, limit=max(1, min(limit, 5)))
        return json.dumps(
            [hit.model_dump() for hit in hits],
            ensure_ascii=False,
        )

    async def read_knowledge_source(source_id: str) -> str:
        """读取指定 source_id 的完整参考资料。"""

        document = knowledge_base.get(source_id)
        if document is None:
            return json.dumps(
                {"error": f"未找到参考资料：{source_id}"},
                ensure_ascii=False,
            )
        return json.dumps(document.model_dump(), ensure_ascii=False)

    async def find_claim_evidence(claim: str, limit: int = 3) -> str:
        """查找可能支持某条事实陈述的原文证据，不替代人工事实核验。"""

        hits = knowledge_base.search(claim, limit=max(1, min(limit, 5)))
        if not hits:
            return json.dumps(
                {
                    "claim": claim,
                    "status": "no_local_evidence",
                    "message": "本地参考材料中没有找到相关证据。",
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "claim": claim,
                "status": "candidate_evidence",
                "evidence": [hit.model_dump() for hit in hits],
            },
            ensure_ascii=False,
        )

    return ToolBundle(
        search_knowledge=search_knowledge,
        read_knowledge_source=read_knowledge_source,
        find_claim_evidence=find_claim_evidence,
    )
