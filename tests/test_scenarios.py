import pytest

from src.scenarios.fact_extractor import build_scenario_query, extract_scenario_facts


def test_extracts_relevant_scenario_facts():
    text = "While the ball was in play, a defender used excessive force in a tackle outside the penalty area."
    facts = extract_scenario_facts(text)
    assert facts.ball_status == "in_play"
    assert facts.severity == "excessive_force"
    assert facts.location == "outside the penalty area"
    assert "tackle" in facts.incident_types
    assert "excessive force" in build_scenario_query(text, facts)


@pytest.mark.parametrize(
    "text",
    [
        "The challenge was careless, not reckless.",
        "The defender did not use excessive force.",
        "It is unclear whether the challenge was reckless.",
        "The challenge seemed reckless.",
    ],
)
def test_does_not_treat_qualified_severity_as_a_fact(text):
    assert extract_scenario_facts(text).severity == "unknown"


def test_corner_kick_and_vary_do_not_set_unrelated_incident_hints():
    facts = extract_scenario_facts("A player takes a corner kick. Pitch dimensions vary.")
    assert facts.incident_types == ["restart"]
