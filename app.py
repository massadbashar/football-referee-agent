from __future__ import annotations

import logging
from collections.abc import Callable

import streamlit as st

from src.config import get_settings
from src.ingestion.indexer import KnowledgeBaseIndexer
from src.llm.openrouter import OpenRouterError
from src.rag.referee_agent import RefereeAgent
from src.schemas import AgentResult, RefereeDecision


RULEBOOK_URL = "https://www.theifab.com/laws-of-the-game-documents/?language=all&year=2026%2F27"
SCENARIO_EXAMPLE = (
    "While the ball was in play, a defender made a reckless tackle "
    "on an attacker just outside the penalty area."
)
QUESTION_EXAMPLE = "Can a player be offside directly from a goal kick?"
LOGGER = logging.getLogger(__name__)

st.set_page_config(page_title="Football Referee Laws Assistant", page_icon="⚽")
settings = get_settings()


@st.cache_resource
def get_agent() -> RefereeAgent:
    return RefereeAgent(settings)


def show_sources(result: AgentResult) -> None:
    with st.expander("Sources and retrieved passages"):
        for index, source in enumerate(result.sources, start=1):
            if index > 1:
                st.divider()
            st.markdown(f"**[S{index}] {source.citation}**")
            if source.section:
                st.caption(f"Section: {source.section}")
            st.write(source.text)
        if result.graph_steps:
            st.caption("LangGraph: " + " → ".join(result.graph_steps))


def show_decision(decision: RefereeDecision) -> None:
    st.subheader("Decision")
    restart_column, discipline_column = st.columns(2)
    with restart_column:
        st.markdown("**Restart**")
        st.write(decision.restart_decision)
        st.caption(decision.restart_law)
    with discipline_column:
        st.markdown("**Disciplinary action**")
        st.write(decision.disciplinary_action)

    st.markdown("**Incident**")
    st.write(f"{decision.entity_classification} · {decision.offence_type}")
    st.markdown("**Reasoning**")
    st.write(decision.reasoning_summary)


def show_result(result: AgentResult, *, scenario: bool) -> None:
    decision = result.decision
    if decision is None:
        st.write(result.answer)
    elif decision.status == "insufficient_evidence":
        st.subheader("Insufficient evidence")
        st.info(decision.reasoning_summary)
    elif scenario:
        show_decision(decision)
    else:
        st.subheader("Answer")
        st.write(decision.reasoning_summary)

    if decision and decision.missing_facts:
        st.markdown("**Missing facts**")
        for fact in decision.missing_facts:
            st.markdown(f"- {fact}")
    if result.sources:
        show_sources(result)


def run_action(action: Callable[[], AgentResult], result_key: str) -> None:
    st.session_state.pop(result_key, None)
    try:
        with st.spinner("Checking the Laws of the Game…"):
            st.session_state[result_key] = action()
    except ValueError as exc:
        st.warning(str(exc))
    except OpenRouterError:
        st.error("OpenRouter could not return a usable answer. Check the API key, model, and rate limits.")
    except Exception:
        LOGGER.exception("Referee assistant request failed")
        st.error("The assistant could not complete the request. See the Streamlit terminal for details.")


def load_example(input_key: str, result_key: str, example: str) -> None:
    st.session_state[input_key] = example
    st.session_state.pop(result_key, None)


st.title("Football Referee Laws Assistant")
st.write("Ask about the Laws of the Game or work through a hypothetical match incident.")

status = KnowledgeBaseIndexer(settings).status()

with st.sidebar:
    st.header("Rulebook")
    st.write("IFAB Laws of the Game 2026/27")
    st.caption("Effective 1 July 2026")
    st.markdown(f"[Official IFAB documents]({RULEBOOK_URL})")
    st.caption("For referee training and discussion.")

if not status["ready"]:
    st.subheader("Set up the rulebook")
    st.markdown(
        f"1. Download the [2026/27 English single-page PDF]({RULEBOOK_URL}).\n"
        "2. Place the PDF in `data/regulations/`.\n"
        "3. Run ingestion from the project directory, then reload this page."
    )
    st.code("python -m src.cli ingest", language="bash")
    st.stop()

can_generate = bool(settings.openrouter_api_key)
if not can_generate:
    st.info("Copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, then restart Streamlit to enable answers.")

scenario_tab, qa_tab, kb_tab = st.tabs(["Scenario analysis", "Ask the Laws", "Knowledge base"])

with scenario_tab:
    st.button(
        "Load an example incident",
        on_click=load_example,
        args=("scenario_input", "scenario_result", SCENARIO_EXAMPLE),
    )
    with st.form("scenario"):
        scenario = st.text_area(
            "Describe the incident in English",
            key="scenario_input",
            height=150,
            placeholder="Include where it happened and whether the ball was in play.",
        )
        if st.form_submit_button("Analyze scenario", type="primary", disabled=not can_generate):
            run_action(lambda: get_agent().analyze_scenario(scenario), "scenario_result")
    if result := st.session_state.get("scenario_result"):
        show_result(result, scenario=True)

with qa_tab:
    st.button(
        "Load an example question",
        on_click=load_example,
        args=("question_input", "question_result", QUESTION_EXAMPLE),
    )
    with st.form("question"):
        question = st.text_input("Question about the Laws", key="question_input", placeholder=QUESTION_EXAMPLE)
        if st.form_submit_button("Answer question", type="primary", disabled=not can_generate):
            run_action(lambda: get_agent().answer_question(question), "question_result")
    if result := st.session_state.get("question_result"):
        show_result(result, scenario=False)

with kb_tab:
    st.write(f"**{status['total_chunks']:,} passages indexed locally**")
    for document in status["documents"]:
        st.write(document["source_name"])
    st.caption("Run sync after replacing the rulebook PDF.")
    st.code("python -m src.cli sync", language="bash")
    with st.expander("Technical details"):
        st.write(f"**Embedding model** · {status['embedding_model']}")
        st.write(f"**OpenRouter model** · {settings.openrouter_model}")
        st.write(f"**LangSmith tracing** · {'Enabled' if settings.langsmith_enabled else 'Disabled'}")
