import pytest
from langchain_core.documents import Document

from ragbench import chunking

LONG_TEXT = " ".join(f"sentence number {i} about topic {i % 5}." for i in range(200))


def _make_doc() -> Document:
    return Document(
        page_content=LONG_TEXT,
        metadata={"title": "Test Article", "paragraph_offsets": [0], "paragraph_lengths": [len(LONG_TEXT)]},
    )


@pytest.mark.parametrize("strategy", list(chunking.CHUNKING_STRATEGIES))
def test_chunk_documents_respects_size_bounds(strategy):
    chunks = chunking.chunk_documents([_make_doc()], strategy)
    max_size = chunking.CHUNKING_STRATEGIES[strategy]["chunk_size"]

    assert len(chunks) > 1
    # a little slack: splitter may exceed chunk_size slightly to avoid
    # breaking mid-word, but should never be wildly larger
    assert all(len(c.page_content) <= max_size * 1.2 for c in chunks)


@pytest.mark.parametrize("strategy", list(chunking.CHUNKING_STRATEGIES))
def test_chunks_inherit_parent_metadata_and_start_index(strategy):
    chunks = chunking.chunk_documents([_make_doc()], strategy)
    for chunk in chunks:
        assert chunk.metadata["title"] == "Test Article"
        assert "start_index" in chunk.metadata
        assert chunk.metadata["paragraph_offsets"] == [0]


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        chunking.chunk_documents([_make_doc()], "not_a_real_strategy")


def test_smaller_chunk_size_produces_more_chunks():
    naive = chunking.chunk_documents([_make_doc()], "naive_large")
    precise = chunking.chunk_documents([_make_doc()], "small_precise")
    assert len(precise) > len(naive)
