from __future__ import annotations

import re

from src.schemas import ScenarioFacts


INCIDENT_PATTERNS = {
    "offside": r"offside|second[- ]last (?:defender|opponent)",
    "handball": r"hand[ -]?ball|with (?:the|a|their|his|her) (?:hand|arm)",
    "tackle": r"tackl(?:es?|ed|ing)|challenges?",
    "goalkeeper": r"goalkeepers?|keepers?|goalies?",
    "penalty_kick": r"penalty kicks?|penalty spot",
    "substitution": r"substitut(?:e[ds]?|ions?)",
    "injury": r"injur(?:y|ies|ed)|concussion|treatment",
    "misconduct": r"violent conduct|serious foul play|dissent|abusive",
    "var": r"var|video assistant referees?|on[- ]field review",
    "restart": r"free kicks?|throw[- ]ins?|goal kicks?|corner kicks?|dropped ball",
}

QUALIFIER = re.compile(
    r"\b(?:not|never|no|without|whether|if|unclear|unsure|possibly|maybe|may|might|could|seem(?:s|ed)?)\b"
    r"|n['’]t\b"
)


def _asserted_detail(text: str, patterns: dict[str, str]) -> str | None:
    matches = [
        (value, match)
        for value, pattern in patterns.items()
        for match in re.finditer(rf"\b(?:{pattern})\b", text)
    ]
    values = {value for value, _ in matches}
    if len(values) != 1:
        return None

    for _, match in matches:
        # Negation and uncertainty in the same clause make a keyword unsafe to
        # present as an established fact. The model also sees the original text.
        before = re.split(r"[.!?,;:\n]", text[:match.start()])[-1]
        after = re.split(r"[.!?,;:\n]", text[match.end():], maxsplit=1)[0]
        if QUALIFIER.search(before) or QUALIFIER.search(after):
            return None
    return next(iter(values))


def extract_scenario_facts(text: str) -> ScenarioFacts:
    lowered = text.lower()
    incident_types = [
        name for name, pattern in INCIDENT_PATTERNS.items()
        if re.search(rf"\b(?:{pattern})\b", lowered)
    ]
    locations = ("inside the penalty area", "outside the penalty area", "goal area", "touchline", "halfway line")
    location = _asserted_detail(lowered, {phrase: phrase for phrase in locations})

    ball_status = _asserted_detail(
        lowered,
        {
            "in_play": r"ball (?:was|is) in play",
            "out_of_play": r"ball (?:was|is) out of play|after play (?:had )?stopped",
        },
    ) or "unknown"
    severity = _asserted_detail(
        lowered,
        {
            "excessive_force": r"excessive force|endanger(?:s|ed)? the safety",
            "reckless": r"reckless(?:ly)?",
            "careless": r"careless(?:ly)?",
        },
    ) or "unknown"

    sanctions = []
    if re.search(r"\b(?:red cards?|send(?:ing)?[- ]off|sent off)\b", lowered):
        sanctions.append("sending-off")
    if re.search(r"\b(?:yellow cards?|caution(?:s|ed|ing)?)\b", lowered):
        sanctions.append("caution")

    terms = incident_types.copy()
    if location:
        terms.append(location)
    if severity != "unknown":
        terms.append(severity.replace("_", " "))

    return ScenarioFacts(
        incident_types=incident_types,
        location=location,
        ball_status=ball_status,
        severity=severity,
        mentioned_sanctions=sanctions,
        retrieval_terms=terms,
    )


def build_scenario_query(text: str, facts: ScenarioFacts) -> str:
    return "\n".join([text, *facts.retrieval_terms]).strip()
