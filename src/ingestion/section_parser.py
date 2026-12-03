from __future__ import annotations

import re
from dataclasses import dataclass

from src.schemas import PageDocument


LAW_TITLES = {
    1: "The Field of Play",
    2: "The Ball",
    3: "The Players",
    4: "The Players' Equipment",
    5: "The Referee",
    6: "The Other Match Officials",
    7: "The Duration of the Match",
    8: "The Start and Restart of Play",
    9: "The Ball in and out of Play",
    10: "Determining the Outcome of a Match",
    11: "Offside",
    12: "Fouls and Misconduct",
    13: "Free Kicks",
    14: "The Penalty Kick",
    15: "The Throw-in",
    16: "The Goal Kick",
    17: "The Corner Kick",
}

LAW_START_PAGES = {
    45: 1,
    55: 2,
    59: 3,
    67: 4,
    73: 5,
    85: 6,
    93: 7,
    97: 8,
    101: 9,
    103: 10,
    109: 11,
    115: 12,
    131: 13,
    135: 14,
    141: 15,
    145: 16,
    149: 17,
}


@dataclass
class PageSection:
    content_type: str
    law_number: int | None
    law_title: str | None
    section: str | None


class SectionParser:
    """Infers useful IFAB hierarchy from page text and printed footers."""

    footer_pattern = re.compile(r"\|\s*Law\s+(\d{1,2})\s*\|", re.IGNORECASE)

    def __init__(self) -> None:
        self.current_law: int | None = None

    def parse(self, page: PageDocument) -> PageSection:
        footer_match = self.footer_pattern.search(page.raw_text)
        if footer_match:
            candidate = int(footer_match.group(1))
            if candidate in LAW_TITLES:
                self.current_law = candidate

        content_type = "law"
        law_number = self._law_for_page(page.page_number) or self.current_law
        if 152 <= page.page_number < 162:
            content_type, law_number = "var_protocol", None
        elif 162 <= page.page_number < 166:
            content_type, law_number = "fifa_quality", None
        elif 166 <= page.page_number < 194:
            content_type, law_number = "change_note", None
        elif 194 <= page.page_number < 208:
            content_type, law_number = "glossary", None
        elif page.page_number >= 208:
            content_type, law_number = "practical_guidance", None
        elif page.page_number < 43:
            content_type, law_number = "protocol", None

        law_title = LAW_TITLES.get(law_number) if law_number else None
        section = self._section_heading(page.text, law_title)
        return PageSection(content_type, law_number, law_title, section)

    @staticmethod
    def _law_for_page(page_number: int) -> int | None:
        if not 45 <= page_number < 152:
            return None
        starts = [start for start in LAW_START_PAGES if start <= page_number]
        return LAW_START_PAGES[max(starts)] if starts else None

    @staticmethod
    def _section_heading(text: str, law_title: str | None) -> str | None:
        ignored = {"ifab", "laws of the game", "laws", "contents"}
        for line in text.splitlines()[:12]:
            candidate = re.sub(r"^\d+[.)]?\s*", "", line).strip()
            if not candidate or len(candidate) > 100:
                continue
            if candidate.lower() in ignored or candidate.lower().startswith("laws of the game"):
                continue
            if law_title and candidate.lower() == law_title.lower():
                continue
            if len(candidate.split()) <= 12:
                return candidate
        return law_title
