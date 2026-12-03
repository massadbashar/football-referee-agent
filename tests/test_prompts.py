from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src.rag.prompts import SYSTEM_PROMPT, format_context, qa_chain
from src.schemas import RetrievedChunk


def test_context_uses_stable_source_labels_and_page():
    source = RetrievedChunk(
        id="1",
        text="A sample rule.",
        source_name="laws.pdf",
        page_number=115,
        edition="2026/27",
        content_type="law",
        law_number=12,
        law_title="Fouls and Misconduct",
    )
    context = format_context([source])
    assert "[S1]" in context
    assert "page 115" in context
    assert "IDENTIFY ENTITIES" in SYSTEM_PROMPT
    assert "NEVER a rostered player/official" in SYSTEM_PROMPT


def test_generation_requests_json_mode_and_supplies_the_schema():
    from src.schemas import RefereeDecision

    decision = RefereeDecision.insufficient_evidence("No applicable passage.")

    def respond(prompt, *, response_format):
        assert response_format == {"type": "json_object"}
        instructions = prompt.to_messages()[-1].content
        assert '"missing_facts"' in instructions
        assert '"insufficient_evidence"' in instructions
        return AIMessage(content=decision.model_dump_json())

    chain = qa_chain(RunnableLambda(respond))
    assert chain.invoke({"question": "What is offside?", "context": "Sample context"}) == decision
