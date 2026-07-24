"""
Chunking strategies under benchmark.

Each strategy is deliberately named after what it demonstrates about the
course's "bad chunking" failure mode, not just its parameters:

- naive_large: oversized chunks with no overlap. Cheap to index, but each
  chunk drags in unrelated content and can split the sentence that actually
  answers the question across a chunk boundary.
- recursive_overlap: the standard "fixed" baseline (moderate size + overlap),
  splitting on paragraph/sentence boundaries where possible.
- small_precise: small chunks with a bit of overlap. Sharper retrieval per
  chunk, but the tradeoff is more retrieval noise and less surrounding
  context for the generator.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNKING_STRATEGIES = {
    "naive_large": {"chunk_size": 1500, "chunk_overlap": 0},
    "recursive_overlap": {"chunk_size": 500, "chunk_overlap": 50},
    "small_precise": {"chunk_size": 200, "chunk_overlap": 20},
}


def chunk_documents(documents: list[Document], strategy: str) -> list[Document]:
    if strategy not in CHUNKING_STRATEGIES:
        raise ValueError(
            f"Unknown chunking strategy '{strategy}'. "
            f"Available: {list(CHUNKING_STRATEGIES)}"
        )

    params = CHUNKING_STRATEGIES[strategy]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=params["chunk_size"],
        chunk_overlap=params["chunk_overlap"],
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,  # lets us map each chunk back to its source paragraph
    )
    return splitter.split_documents(documents)
