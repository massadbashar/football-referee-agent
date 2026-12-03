from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from src.ingestion.chunker import split_tokens, split_words


def test_token_splitter_counts_subwords_and_special_tokens():
    vocab = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "referee": 3, "un": 4, "##fair": 5}
    backend = Tokenizer(WordPiece(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    text = "referee unfair referee unfair referee unfair"

    chunks = split_tokens(text, tokenizer, max_sequence_length=8, chunk_overlap=2)

    assert chunks == ["referee unfair referee unfair", "unfair referee unfair"]
    assert all(len(tokenizer.encode(chunk)) <= 8 for chunk in chunks)


def test_split_words_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(25))
    chunks = split_words(text, max_words=10, overlap_words=2)
    assert len(chunks) == 3
    assert len(chunks[0].split()) == 10
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]


def test_split_words_rejects_invalid_overlap():
    try:
        split_words("hello", max_words=5, overlap_words=5)
    except ValueError as exc:
        assert "greater" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
