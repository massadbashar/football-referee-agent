from __future__ import annotations

from src.config import Settings
from src.graph.referee_graph import RefereeWorkflow
from src.llm.openrouter import OpenRouterClient
from src.rag.retriever import LawsRetriever
from src.schemas import AgentResult


class RefereeAgent:
    """Public facade over the compiled LangGraph workflow."""

    def __init__(
        self,
        settings: Settings,
        retriever: LawsRetriever | None = None,
        llm: OpenRouterClient | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever or LawsRetriever(settings)
        self.llm = llm or OpenRouterClient(settings)
        self.workflow = RefereeWorkflow(settings, self.retriever, self.llm)
        self.graph = self.workflow.graph

    def analyze_scenario(self, scenario: str) -> AgentResult:
        scenario = scenario.strip()
        if not scenario:
            raise ValueError("Enter a match scenario to analyze.")
        state = self.workflow.invoke("scenario", scenario)
        return AgentResult(
            answer=state["answer"],
            decision=state["decision"],
            sources=state["sources"],
            scenario_facts=state.get("facts"),
            graph_steps=state.get("steps", []),
        )

    def answer_question(self, question: str) -> AgentResult:
        question = question.strip()
        if not question:
            raise ValueError("Enter a question about the Laws of the Game.")
        state = self.workflow.invoke("question", question)
        return AgentResult(
            answer=state["answer"],
            decision=state["decision"],
            sources=state["sources"],
            graph_steps=state.get("steps", []),
        )
