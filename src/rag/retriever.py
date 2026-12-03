from __future__ import annotations

import re

from langchain_chroma import Chroma

from src.config import Settings
from src.rag.embeddings import LocalEmbeddingService
from src.schemas import RetrievedChunk


LAW_TOPICS = {
    1: r"field of play|pitch dimensions|dimensions|field markings",
    3: r"substitut(?:e[ds]?|ions?)",
    8: r"dropped ball",
    9: r"ball in and out of play",
    11: r"offside|second[- ]last (?:defender|opponent)",
    12: r"hand[ -]?ball|with (?:the|a|their|his|her) (?:hand|arm)|tackl(?:es?|ed|ing)|challenges?|reckless|careless|excessive force|dogso|violent conduct|fouls?",
    13: r"free kicks?",
    14: r"penalty kicks?",
    15: r"throw[- ]ins?",
    16: r"goal kicks?",
    17: r"corner kicks?",
}


class LawsRetriever:
    """LangChain Chroma retriever over the persistent IFAB collection."""

    def __init__(
        self,
        settings: Settings,
        embedder: LocalEmbeddingService | None = None,
        vector_store=None,
    ) -> None:
        if not settings.knowledge_base_ready and vector_store is None:
            raise RuntimeError("Knowledge base is not initialized. Run: python -m src.cli ingest")
        self.settings = settings
        self.embedder = embedder or LocalEmbeddingService(settings.embedding_model)
        self.vector_store = vector_store or Chroma(
            collection_name=settings.collection_name,
            embedding_function=self.embedder,
            persist_directory=str(settings.vector_store_dir),
        )

    def retrieve(
        self, query: str, k: int | None = None, *, topic_query: str | None = None
    ) -> list[RetrievedChunk]:
        limit = self.settings.retrieval_k if k is None else k
        if limit <= 0:
            return []

        # Reserve the closest relevant passage for each identified topic, then
        # fill the remaining slots with the closest passages across all searches.
        topic_hits: list[RetrievedChunk] = []
        candidates = self._search(query, limit)
        for metadata_filter in self._topic_filters(topic_query or query):
            scoped = self._search(query, limit, metadata_filter)
            if scoped:
                topic_hits.append(scoped[0])
                candidates.extend(scoped)

        ranked = sorted(topic_hits, key=lambda chunk: chunk.distance)
        ranked.extend(sorted(candidates, key=lambda chunk: chunk.distance))
        distinct: dict[str, RetrievedChunk] = {}
        for chunk in ranked:
            distinct.setdefault(chunk.id, chunk)
        return list(distinct.values())[:limit]

    def _search(
        self, query: str, k: int, metadata_filter: dict | None = None
    ) -> list[RetrievedChunk]:
        results = self.vector_store.similarity_search_with_score(query, k=k, filter=metadata_filter)
        chunks: list[RetrievedChunk] = []
        for document, distance in results:
            if distance is None or not float(distance) <= self.settings.max_retrieval_distance:
                continue
            metadata = document.metadata
            source_name = metadata["source_name"]
            page_number = int(metadata["page_number"])
            chunk_id = document.id or f"{source_name}:{page_number}:{document.page_content}"
            chunks.append(
                RetrievedChunk(
                    id=chunk_id,
                    text=document.page_content,
                    distance=float(distance),
                    source_name=source_name,
                    page_number=page_number,
                    edition=metadata.get("edition", "unknown"),
                    content_type=metadata.get("content_type", "law"),
                    law_number=metadata.get("law_number"),
                    law_title=metadata.get("law_title"),
                    section=metadata.get("section"),
                )
            )
        return chunks

    @staticmethod
    def _topic_filters(query: str) -> list[dict]:
        lowered = query.lower()
        laws = {int(number) for number in re.findall(r"\blaw\s+(1[0-7]|[1-9])\b", lowered)}
        laws.update(
            number for number, pattern in LAW_TOPICS.items()
            if re.search(rf"\b(?:{pattern})\b", lowered)
        )
        filters = [{"law_number": number} for number in sorted(laws)]
        if re.search(r"\b(?:var|video assistant referees?)\b", lowered):
            filters.append({"content_type": "var_protocol"})
        return filters
