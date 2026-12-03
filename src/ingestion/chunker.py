from __future__ import annotations

import hashlib

from transformers import PreTrainedTokenizerBase

from src.ingestion.section_parser import SectionParser
from src.schemas import PageDocument, SourceChunk


CHUNKING_VERSION = 2
CHUNK_OVERLAP = 32


def split_tokens(
    text: str,
    tokenizer: PreTrainedTokenizerBase,
    max_sequence_length: int,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Keep each passage within the embedding model's actual token limit."""
    token_budget = max_sequence_length - tokenizer.num_special_tokens_to_add(pair=False)
    if not 0 <= chunk_overlap < token_budget:
        raise ValueError("The token budget must be greater than the nonnegative chunk overlap")
    encoding = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False
    )
    offsets = encoding["offset_mapping"]
    word_ids = encoding.word_ids()
    chunks: list[str] = []
    start = 0
    while start < len(offsets):
        end = min(start + token_budget, len(offsets))
        boundary = end
        while start < boundary < len(offsets) and word_ids[boundary - 1] == word_ids[boundary]:
            boundary -= 1
        if boundary > start:
            end = boundary

        # A split inside an exceptionally long word can change its tokenization.
        for chunk_end in range(end, start, -1):
            chunk = text[offsets[start][0] : offsets[chunk_end - 1][1]]
            if len(tokenizer.encode(chunk, add_special_tokens=False, verbose=False)) <= token_budget:
                end = chunk_end
                chunks.append(chunk)
                break
        else:
            raise ValueError("Source text could not be split within the embedding token budget")

        if end == len(offsets):
            break
        start = max(start + 1, end - chunk_overlap)
        while start < end and word_ids[start - 1] == word_ids[start]:
            start += 1
    return chunks


def split_words(
    text: str,
    max_words: int = 1800,
    overlap_words: int = 200,
) -> list[str]:
    """Split long law text into large, overlapping context windows.

    Word boundaries are used so legal clauses are never cut mid-word. For English
    IFAB prose this is a conservative approximation of the model-token budget.
    """
    if max_words <= overlap_words:
        raise ValueError("max_words must be greater than overlap_words")
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap_words
    return chunks


def build_chunks(
    pages: list[PageDocument], tokenizer: PreTrainedTokenizerBase, max_sequence_length: int
) -> list[SourceChunk]:
    parser = SectionParser()
    chunks: list[SourceChunk] = []
    for page in pages:
        section = parser.parse(page)
        for index, text in enumerate(split_tokens(page.text, tokenizer, max_sequence_length)):
            identity = f"{page.document_hash}:{page.page_number}:{index}:{text}"
            chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            chunks.append(
                SourceChunk(
                    id=chunk_id,
                    text=text,
                    source_name=page.source_name,
                    source_path=page.source_path,
                    document_hash=page.document_hash,
                    page_number=page.page_number,
                    chunk_index=index,
                    content_type=section.content_type,
                    law_number=section.law_number,
                    law_title=section.law_title,
                    section=section.section,
                )
            )
    return chunks
