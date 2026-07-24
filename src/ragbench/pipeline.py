"""
Composes chunking + retrieval + optional reranking + generation into a
runnable "variant", as defined in configs/variants.yaml, and executes a
variant against the golden question set.
"""

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings

from ragbench import chunking, generation, retrieval
from ragbench.corpus import GoldenQuestion, paragraph_index_for_offset

DEFAULT_GEN_MODEL = os.environ.get("OLLAMA_GEN_MODEL", "llama3")
DEFAULT_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")


@dataclass
class Variant:
    name: str
    description: str
    chunking: str
    retrieval: str
    rerank: str  # "none" | "llm_rerank"
    generation: str  # "plain" | "agentic"
    k: int = 4
    top_n: int | None = None
    max_retries: int = 2


@dataclass
class QuestionResult:
    qid: str
    variant_name: str
    question: str
    gold_answer: str | None
    alt_answers: list[str]
    is_impossible: bool
    predicted_answer: str
    retrieved_hit: bool
    retrieved_rank: int | None  # 1-indexed rank of first correct chunk, if any
    latency_seconds: float


def load_variants(config_path: Path) -> list[Variant]:
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    return [Variant(**v) for v in raw["variants"]]


class PipelineContext:
    """Shared, lazily-built resources (models, chunk sets, vector stores)
    reused across all variants so nothing gets recomputed twice."""

    def __init__(
        self,
        gen_model: str = DEFAULT_GEN_MODEL,
        embed_model: str = DEFAULT_EMBED_MODEL,
        llm=None,
        embeddings=None,
    ):
        # llm/embeddings are injectable so tests can supply fakes instead of
        # talking to a real Ollama server.
        self.llm = llm or ChatOllama(model=gen_model, temperature=0)
        self.embeddings = embeddings or OllamaEmbeddings(model=embed_model)
        self._chunks_cache: dict[str, list[Document]] = {}
        self._vectorstore_cache: dict[str, object] = {}

    def get_chunks(self, documents: list[Document], strategy: str) -> list[Document]:
        if strategy not in self._chunks_cache:
            self._chunks_cache[strategy] = chunking.chunk_documents(documents, strategy)
        return self._chunks_cache[strategy]

    def get_vectorstore(self, documents: list[Document], strategy: str):
        if strategy not in self._vectorstore_cache:
            chunks = self.get_chunks(documents, strategy)
            self._vectorstore_cache[strategy] = retrieval.get_vectorstore(
                chunks, strategy, self.embeddings
            )
        return self._vectorstore_cache[strategy]


def _score_retrieval(
    retrieved_docs: list[Document], golden: GoldenQuestion
) -> tuple[bool, int | None]:
    """Did any retrieved chunk come from the paragraph that actually holds
    the gold answer? Returns (hit, 1-indexed rank of first hit)."""
    for rank, doc in enumerate(retrieved_docs, start=1):
        if doc.metadata.get("title") != golden.article_title:
            continue
        start_index = doc.metadata.get("start_index", 0)
        para_idx = paragraph_index_for_offset(doc, start_index)
        if para_idx == golden.paragraph_index:
            return True, rank
    return False, None


def run_variant(
    variant: Variant,
    documents: dict[str, Document],
    golden_questions: list[GoldenQuestion],
    context: PipelineContext,
) -> list[QuestionResult]:
    doc_list = list(documents.values())
    chunks = context.get_chunks(doc_list, variant.chunking)
    vectorstore = context.get_vectorstore(doc_list, variant.chunking)

    base_retriever = retrieval.build_retriever(
        variant.retrieval, vectorstore, chunks, context.llm, k=variant.k
    )

    def retriever_fn(query: str) -> list[Document]:
        docs = base_retriever.invoke(query)
        if variant.rerank == "llm_rerank":
            docs = retrieval.rerank_documents(
                query, docs, context.llm, top_n=variant.top_n or variant.k
            )
        return docs

    results: list[QuestionResult] = []

    for golden in golden_questions:
        start = time.perf_counter()

        if variant.generation == "agentic":
            answer, retrieved_docs = generation.agentic_generate(
                golden.question, retriever_fn, context.llm, max_retries=variant.max_retries
            )
        else:
            retrieved_docs = retriever_fn(golden.question)
            answer = generation.plain_generate(golden.question, retrieved_docs, context.llm)

        latency = time.perf_counter() - start
        hit, rank = _score_retrieval(retrieved_docs, golden)

        results.append(
            QuestionResult(
                qid=golden.qid,
                variant_name=variant.name,
                question=golden.question,
                gold_answer=golden.gold_answer,
                alt_answers=golden.alt_answers,
                is_impossible=golden.is_impossible,
                predicted_answer=answer,
                retrieved_hit=hit,
                retrieved_rank=rank,
                latency_seconds=latency,
            )
        )

    return results
