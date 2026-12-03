from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RefereeDecision(BaseModel):
    """Strict structured result returned by the referee LLM chain."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["answered", "insufficient_evidence"]
    entity_classification: str
    offence_type: str
    restart_law: str
    restart_decision: str
    disciplinary_action: str
    reasoning_summary: str
    missing_facts: list[str]

    @classmethod
    def insufficient_evidence(
        cls, explanation: str, missing_facts: list[str] | None = None
    ) -> RefereeDecision:
        return cls(
            status="insufficient_evidence",
            entity_classification="Not applicable",
            offence_type="Not applicable",
            restart_law="Not applicable",
            restart_decision="Not applicable",
            disciplinary_action="Not applicable",
            reasoning_summary=explanation,
            missing_facts=missing_facts or [],
        )


class PageDocument(BaseModel):
    source_path: str
    source_name: str
    document_hash: str
    page_number: int
    text: str
    raw_text: str = ""


class SourceChunk(BaseModel):
    id: str
    text: str
    source_name: str
    source_path: str
    document_hash: str
    page_number: int
    chunk_index: int
    edition: str = "2026/27"
    effective_date: str = "2026-07-01"
    content_type: str = "law"
    law_number: int | None = None
    law_title: str | None = None
    section: str | None = None

    def chroma_metadata(self) -> dict[str, str | int]:
        metadata: dict[str, str | int] = {
            "source_name": self.source_name,
            "source_path": self.source_path,
            "document_hash": self.document_hash,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "edition": self.edition,
            "effective_date": self.effective_date,
            "content_type": self.content_type,
        }
        if self.law_number is not None:
            metadata["law_number"] = self.law_number
        if self.law_title:
            metadata["law_title"] = self.law_title
        if self.section:
            metadata["section"] = self.section
        return metadata


class RetrievedChunk(BaseModel):
    id: str
    text: str
    distance: float | None = None
    source_name: str
    page_number: int
    edition: str
    content_type: str
    law_number: int | None = None
    law_title: str | None = None
    section: str | None = None

    @property
    def citation(self) -> str:
        law = f"Law {self.law_number}: {self.law_title}" if self.law_number else self.content_type.replace("_", " ").title()
        return f"{law}, page {self.page_number} ({self.edition})"


class ScenarioFacts(BaseModel):
    incident_types: list[str] = Field(default_factory=list)
    location: str | None = None
    ball_status: Literal["in_play", "out_of_play", "unknown"] = "unknown"
    severity: Literal["careless", "reckless", "excessive_force", "unknown"] = "unknown"
    mentioned_sanctions: list[str] = Field(default_factory=list)
    retrieval_terms: list[str] = Field(default_factory=list)


class AgentResult(BaseModel):
    answer: str
    decision: RefereeDecision | None = None
    sources: list[RetrievedChunk]
    scenario_facts: ScenarioFacts | None = None
    graph_steps: list[str] = Field(default_factory=list)
