import json
from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src.config import Settings
from src.rag.referee_agent import RefereeAgent
from src.schemas import RetrievedChunk


class FakeRetriever:
    def retrieve(self, _query, *, topic_query):
        return [
            RetrievedChunk(
                id="law-12",
                text="A reckless challenge must be cautioned.",
                source_name="laws.pdf",
                page_number=115,
                edition="2026/27",
                content_type="law",
                law_number=12,
                law_title="Fouls and Misconduct",
            )
        ]


class FakeLLM:
    def __init__(self, citations="[S1]", status="answered", missing_facts=()):
        content = json.dumps(
            {
                "status": status,
                "entity_classification": "Player (on pitch)",
                "offence_type": "Reckless tackle",
                "restart_law": "Law 12",
                "restart_decision": "Direct free kick",
                "disciplinary_action": "Caution",
                "reasoning_summary": f"The tackle was reckless {citations}.",
                "missing_facts": list(missing_facts),
            }
        )
        self.model = RunnableLambda(lambda _prompt, **_kwargs: AIMessage(content=content))


def test_scenario_runs_through_compiled_langgraph():
    settings = replace(Settings(), openrouter_api_key="test", langsmith_tracing=False)
    agent = RefereeAgent(settings, retriever=FakeRetriever(), llm=FakeLLM())
    result = agent.analyze_scenario("A player makes a reckless tackle while the ball was in play.")
    assert result.graph_steps == ["prepare_scenario", "retrieve_laws", "generate_answer"]
    assert result.scenario_facts.severity == "reckless"
    assert "Caution" in result.answer
    assert result.decision.entity_classification == "Player (on pitch)"


def test_question_takes_question_branch():
    settings = replace(Settings(), openrouter_api_key="test", langsmith_tracing=False)
    agent = RefereeAgent(settings, retriever=FakeRetriever(), llm=FakeLLM())
    result = agent.answer_question("What is a reckless tackle?")
    assert result.graph_steps == ["prepare_question", "retrieve_laws", "generate_answer"]
    assert result.decision.status == "answered"


@pytest.mark.parametrize("citations", ["", "[S99]", "[S1] [S2]"])
def test_unresolvable_citations_yield_insufficient_evidence(citations):
    settings = replace(Settings(), openrouter_api_key="test", langsmith_tracing=False)
    agent = RefereeAgent(settings, retriever=FakeRetriever(), llm=FakeLLM(citations=citations))
    result = agent.answer_question("What is a reckless tackle?")
    assert result.decision.status == "insufficient_evidence"
    assert "Caution" not in result.answer


def test_workflow_returns_missing_facts_when_the_model_cannot_decide():
    settings = replace(Settings(), openrouter_api_key="test", langsmith_tracing=False)
    llm = FakeLLM(status="insufficient_evidence", missing_facts=["Where was the contact?"])
    agent = RefereeAgent(settings, retriever=FakeRetriever(), llm=llm)
    result = agent.analyze_scenario("There was a reckless tackle.")
    assert result.decision.status == "insufficient_evidence"
    assert result.decision.missing_facts == ["Where was the contact?"]
    assert result.decision.disciplinary_action == "Not applicable"


def test_workflow_skips_the_model_when_no_relevant_evidence_is_found():
    class EmptyRetriever:
        def retrieve(self, _query, *, topic_query):
            return []

    def unexpected_call(_prompt, **_kwargs):
        pytest.fail("The model should be skipped when retrieval has no evidence")

    settings = replace(Settings(), openrouter_api_key="test", langsmith_tracing=False)
    llm = FakeLLM()
    llm.model = RunnableLambda(unexpected_call)
    agent = RefereeAgent(settings, retriever=EmptyRetriever(), llm=llm)
    result = agent.answer_question("What is the population of Tokyo?")
    assert result.decision.status == "insufficient_evidence"
    assert result.sources == []
    assert result.graph_steps == ["prepare_question", "retrieve_laws", "insufficient_evidence"]
