from dataclasses import replace
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.config import Settings
from src.schemas import AgentResult, RefereeDecision


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_fresh_checkout_shows_setup_without_creating_an_index(tmp_path, monkeypatch):
    settings = replace(
        Settings(),
        vector_store_dir=tmp_path / "vector_store",
        manifest_path=tmp_path / "source_manifest.json",
    )
    monkeypatch.setattr("src.config.get_settings", lambda: settings)

    app = AppTest.from_file(APP_PATH).run(timeout=15)

    assert len(app.exception) == 0
    assert any(heading.value == "Set up the rulebook" for heading in app.subheader)
    assert any(code.value == "python -m src.cli ingest" for code in app.code)
    assert not settings.vector_store_dir.exists()


def test_ready_app_loads_an_example_and_displays_a_rules_answer(tmp_path, monkeypatch):
    settings = replace(
        Settings(),
        vector_store_dir=tmp_path / "vector_store",
        manifest_path=tmp_path / "source_manifest.json",
        openrouter_api_key="test",
    )
    settings.vector_store_dir.mkdir()
    settings.manifest_path.write_text('{"total_chunks": 1}', encoding="utf-8")
    monkeypatch.setattr("src.config.get_settings", lambda: settings)

    answer = "There is no offside offence directly from a goal kick [S1]."

    class FakeAgent:
        def __init__(self, _settings):
            pass

        def answer_question(self, question):
            assert question == "Can a player be offside directly from a goal kick?"
            return AgentResult(
                answer=answer,
                decision=RefereeDecision(
                    status="answered",
                    entity_classification="Not applicable",
                    offence_type="Not applicable",
                    restart_law="Not applicable",
                    restart_decision="Not applicable",
                    disciplinary_action="Not applicable",
                    reasoning_summary=answer,
                    missing_facts=[],
                ),
                sources=[],
            )

    monkeypatch.setattr("src.rag.referee_agent.RefereeAgent", FakeAgent)

    app = AppTest.from_file(APP_PATH).run(timeout=15)
    assert len(app.exception) == 0
    assert "Football Referee Laws Assistant" in app.title[0].value
    assert [tab.label for tab in app.tabs] == ["Scenario analysis", "Ask the Laws", "Knowledge base"]

    next(button for button in app.button if button.label == "Load an example question").click().run()
    assert app.text_input(key="question_input").value == "Can a player be offside directly from a goal kick?"

    next(button for button in app.button if button.label == "Answer question").click().run()
    assert len(app.exception) == 0
    assert any(heading.value == "Answer" for heading in app.subheader)
    assert any(markdown.value == answer for markdown in app.markdown)
