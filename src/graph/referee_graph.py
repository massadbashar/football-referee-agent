from __future__ import annotations

import operator
import re
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from src.config import Settings
from src.llm.openrouter import OpenRouterClient, OpenRouterError
from src.rag.prompts import format_context, qa_chain, scenario_chain
from src.rag.retriever import LawsRetriever
from src.schemas import RefereeDecision, RetrievedChunk, ScenarioFacts
from src.scenarios.fact_extractor import build_scenario_query, extract_scenario_facts


class RefereeGraphState(TypedDict, total=False):
    mode: Literal["scenario", "question"]
    user_input: str
    facts: ScenarioFacts
    retrieval_query: str
    sources: list[RetrievedChunk]
    answer: str
    decision: RefereeDecision
    steps: Annotated[list[str], operator.add]


class RefereeWorkflow:
    """Compiled LangGraph RAG workflow with inspectable decision stages."""

    def __init__(
        self,
        settings: Settings,
        retriever: LawsRetriever,
        llm: OpenRouterClient,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.scenario_runnable = scenario_chain(llm.model)
        self.qa_runnable = qa_chain(llm.model)
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(RefereeGraphState)
        builder.add_node("prepare_scenario", self._prepare_scenario)
        builder.add_node("prepare_question", self._prepare_question)
        builder.add_node("retrieve_laws", self._retrieve_laws)
        builder.add_node("generate_answer", self._generate_answer)
        builder.add_conditional_edges(
            START,
            self._route_mode,
            {"scenario": "prepare_scenario", "question": "prepare_question"},
        )
        builder.add_edge("prepare_scenario", "retrieve_laws")
        builder.add_edge("prepare_question", "retrieve_laws")
        builder.add_edge("retrieve_laws", "generate_answer")
        builder.add_edge("generate_answer", END)
        return builder.compile()

    @staticmethod
    def _route_mode(state: RefereeGraphState) -> str:
        return state["mode"]

    @staticmethod
    def _prepare_scenario(state: RefereeGraphState) -> dict:
        facts = extract_scenario_facts(state["user_input"])
        return {
            "facts": facts,
            "retrieval_query": build_scenario_query(state["user_input"], facts),
            "steps": ["prepare_scenario"],
        }

    @staticmethod
    def _prepare_question(state: RefereeGraphState) -> dict:
        return {"retrieval_query": state["user_input"], "steps": ["prepare_question"]}

    def _retrieve_laws(self, state: RefereeGraphState) -> dict:
        sources = self.retriever.retrieve(state["retrieval_query"], topic_query=state["user_input"])
        return {"sources": sources, "steps": ["retrieve_laws"]}

    def _generate_answer(self, state: RefereeGraphState) -> dict:
        if state["sources"]:
            decision = self._invoke_model(state)
            labels = set(re.findall(r"\[(S[0-9]+)\]", decision.reasoning_summary, flags=re.IGNORECASE))
            available_labels = {f"S{index}" for index in range(1, len(state["sources"]) + 1)}
            if labels - available_labels or (decision.status == "answered" and not labels):
                decision = RefereeDecision.insufficient_evidence(
                    "The generated answer could not be verified against the retrieved IFAB passages."
                )
            elif decision.status == "insufficient_evidence":
                decision = RefereeDecision.insufficient_evidence(
                    decision.reasoning_summary, decision.missing_facts
                )
        else:
            decision = RefereeDecision.insufficient_evidence(
                "No sufficiently relevant IFAB passage was found. Try specifying the incident or Law."
            )
        return {
            "answer": decision.model_dump_json(indent=2),
            "decision": decision,
            "steps": ["generate_answer" if state["sources"] else "insufficient_evidence"],
        }

    def _invoke_model(self, state: RefereeGraphState) -> RefereeDecision:
        context = format_context(state["sources"])
        try:
            if state["mode"] == "scenario":
                return self.scenario_runnable.invoke(
                    {
                        "question": state["user_input"],
                        "facts_json": state["facts"].model_dump_json(indent=2),
                        "context": context,
                    }
                )
            return self.qa_runnable.invoke({"question": state["user_input"], "context": context})
        except Exception as exc:
            raise OpenRouterError(f"OpenRouter generation failed: {exc}") from exc

    def invoke(self, mode: Literal["scenario", "question"], user_input: str) -> RefereeGraphState:
        return self.graph.invoke(
            {"mode": mode, "user_input": user_input, "steps": []},
            config={
                "run_name": f"referee-{mode}-rag",
                "tags": ["ifab", "rag", "langgraph"],
                "metadata": {"edition": "2026/27", "mode": mode},
            },
        )
