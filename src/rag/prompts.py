from __future__ import annotations

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.schemas import RefereeDecision, RetrievedChunk


SYSTEM_PROMPT = """You help users apply the IFAB Laws of the Game.
Before outputting any decision, follow these explicit evaluation steps:
1. IDENTIFY ENTITIES: Classify every person involved strictly into one category:
   - Player (on pitch)
   - Substitute / Substituted / Sent-off player
   - Team Official
   - Outside Agent (spectator, animal, object, drone - NEVER a rostered player/official)
2. IDENTIFY ACTION & LOCATION: Determine the exact location of interference and whether it involved the match ball, an opponent, or an object.
3. SELECT THE LAW: Apply the specific IFAB Law for that exact entity and location.
4. DO NOT offer speculative alternative scenarios (e.g., "if it was an outside agent") if the prompt explicitly defines the entity as a substitute or player.
5. Check whether the retrieved passages support the answer. Use status "answered" only for a supported answer and cite at least one supplied [S#] label in reasoning_summary. If the passages or material facts are insufficient, use status "insufficient_evidence" and explain what is needed. Use "Not applicable" for fields without a supported value. List concrete missing facts in missing_facts, or return an empty list.
"""


DECISION_PARSER = PydanticOutputParser(pydantic_object=RefereeDecision)


SCENARIO_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            """Analyze this hypothetical match incident.

INCIDENT:
{question}

HEURISTIC SCENARIO HINTS:
{facts_json}

RETRIEVED IFAB CONTEXT:
{context}

Use the incident text to establish the facts. Treat the hints as tentative and defer to the incident text if they differ. Ground every Laws claim in the retrieved context and return the required JSON object.""",
        ),
    ]
)


QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            """Answer this question about the Laws of the Game:

QUESTION:
{question}

RETRIEVED IFAB CONTEXT:
{context}

Ground every Laws claim in the retrieved context. Give the direct answer in reasoning_summary. For fields that do not apply to this general question, use "Not applicable".""",
        ),
    ]
)


def format_context(sources: list[RetrievedChunk]) -> str:
    blocks = []
    for index, source in enumerate(sources, start=1):
        blocks.append(
            f"[S{index}] {source.citation}; section: {source.section or 'not identified'}\n{source.text}"
        )
    return "\n\n---\n\n".join(blocks)


def scenario_chain(chat_model):
    return _decision_chain(SCENARIO_PROMPT, chat_model)


def qa_chain(chat_model):
    return _decision_chain(QA_PROMPT, chat_model)


def _decision_chain(prompt: ChatPromptTemplate, chat_model):
    json_prompt = prompt + HumanMessage(content=DECISION_PARSER.get_format_instructions())
    return json_prompt | chat_model.bind(response_format={"type": "json_object"}) | DECISION_PARSER
