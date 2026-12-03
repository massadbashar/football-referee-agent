from src.ingestion.section_parser import SectionParser
from src.schemas import PageDocument


def test_detects_law_from_ifab_footer():
    page = PageDocument(
        source_path="laws.pdf",
        source_name="laws.pdf",
        document_hash="abc",
        page_number=115,
        text="Fouls and Misconduct\nDirect free kick\nA direct free kick is awarded...",
        raw_text="Laws of the Game 2026/27 | Law 12 | Fouls and Misconduct",
    )
    section = SectionParser().parse(page)
    assert section.law_number == 12
    assert section.law_title == "Fouls and Misconduct"
    assert section.content_type == "law"


def test_page_ranges_distinguish_non_law_sections():
    parser = SectionParser()
    page = PageDocument(
        source_path="laws.pdf",
        source_name="laws.pdf",
        document_hash="abc",
        page_number=153,
        text="Principles\nThe use of VARs is only permitted...",
        raw_text="",
    )
    section = parser.parse(page)
    assert section.content_type == "var_protocol"
    assert section.law_number is None
