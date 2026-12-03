from dataclasses import replace
from pathlib import Path

from langchain_core.documents import Document

from src.config import Settings
from src.rag.retriever import LawsRetriever


class FakeEmbedder:
    def embed_query(self, _text):
        return [0.1, 0.2]

    def embed_documents(self, texts):
        return [[0.1, 0.2] for _ in texts]


class FakeVectorStore:
    def similarity_search_with_score(self, *_args, **_kwargs):
        return [
            (
                Document(
                    id="chunk-1",
                    page_content="A reckless challenge must be cautioned.",
                    metadata={
                        "source_name": "laws.pdf",
                        "page_number": 115,
                        "edition": "2026/27",
                        "content_type": "law",
                        "law_number": 12,
                        "law_title": "Fouls and Misconduct",
                        "section": "Direct free kick",
                    },
                ),
                0.22,
            )
        ]


def test_retriever_maps_langchain_chroma_result():
    settings = replace(Settings(), base_dir=Path("."))
    retriever = LawsRetriever(settings, embedder=FakeEmbedder(), vector_store=FakeVectorStore())
    results = retriever.retrieve("reckless tackle")
    assert results[0].law_number == 12
    assert results[0].page_number == 115
    assert results[0].distance == 0.22


def test_retriever_routes_clear_topics_to_metadata():
    assert LawsRetriever._topic_filters("Was the attacker offside?") == [{"law_number": 11}]
    assert LawsRetriever._topic_filters("When may VAR intervene?") == [{"content_type": "var_protocol"}]
    assert LawsRetriever._topic_filters("A reckless tackle") == [{"law_number": 12}]
    assert LawsRetriever._topic_filters("Do dimensions vary across pitches?") == [{"law_number": 1}]
    assert LawsRetriever._topic_filters("Can VAR review offside?") == [
        {"law_number": 11},
        {"content_type": "var_protocol"},
    ]


def test_retrieval_keeps_multiple_topics_and_distinct_chunks_on_one_page():
    offside_metadata = {
        "source_name": "laws.pdf",
        "page_number": 111,
        "law_number": 11,
    }
    offside = [
        (Document(id="offside-1", page_content="First offside passage.", metadata=offside_metadata), 0.2),
        (Document(id="offside-2", page_content="Second offside passage.", metadata=offside_metadata), 0.3),
    ]
    var = (
        Document(
            id="var",
            page_content="Reviewable match incidents.",
            metadata={"source_name": "laws.pdf", "page_number": 154, "content_type": "var_protocol"},
        ),
        0.4,
    )

    class ScopedVectorStore:
        def similarity_search_with_score(self, _query, k, filter):
            if filter == {"content_type": "var_protocol"}:
                return [var]
            return offside

    retriever = LawsRetriever(Settings(), embedder=FakeEmbedder(), vector_store=ScopedVectorStore())
    results = retriever.retrieve("Can VAR review offside?", k=3)
    assert [chunk.id for chunk in results] == ["offside-1", "var", "offside-2"]


def test_retrieval_filters_out_distant_passages():
    class DistantVectorStore(FakeVectorStore):
        def similarity_search_with_score(self, *args, **kwargs):
            return [(document, 0.89) for document, _ in super().similarity_search_with_score(*args, **kwargs)]

    retriever = LawsRetriever(Settings(), embedder=FakeEmbedder(), vector_store=DistantVectorStore())
    assert retriever.retrieve("What is the population of Tokyo?") == []
