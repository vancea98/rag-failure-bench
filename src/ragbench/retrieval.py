"""
Retrieval strategies under benchmark, plus an optional LLM-based reranking
stage. Vector stores are cached on disk per chunking strategy so re-running
the benchmark doesn't re-embed the corpus every time.

Reuses patterns from the course's advanced_rag.py (EnsembleRetriever +
BM25Retriever for hybrid search, MultiQueryRetriever for query reformulation)
and 04_agentic_rag.py's relevance-grading prompt (reused here as a rerank
stage), both adapted to run against a local ChatOllama instead of OpenAI.
"""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_ollama import ChatOllama

CHROMA_DIR = Path(__file__).resolve().parents[2] / "data" / "chroma"

RETRIEVAL_STRATEGIES = ["similarity", "hybrid", "multi_query"]

RERANK_GRADING_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a relevance grader. Given a query and a document, output "
            "ONLY a number between 0 and 1 rating how relevant the document is "
            "to answering the query. 1.0 = directly answers it, 0.0 = unrelated. "
            "Output ONLY the number.",
        ),
        ("human", "Query: {query}\n\nDocument: {document}\n\nRelevance score (0-1):"),
    ]
)


def get_vectorstore(
    chunks: list[Document],
    strategy_name: str,
    embeddings,
    batch_size: int = 50,
) -> Chroma:
    """Build (or reuse) a persisted Chroma collection for a given chunking
    strategy so repeated benchmark runs don't re-embed the corpus."""
    persist_dir = str(CHROMA_DIR / strategy_name)
    collection_name = f"ragbench_{strategy_name}"

    db = Chroma(
        embedding_function=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )

    if db._collection.count() == 0:
        for i in range(0, len(chunks), batch_size):
            db.add_documents(chunks[i : i + batch_size])

    return db


def build_retriever(
    strategy: str,
    vectorstore: Chroma,
    chunks: list[Document],
    llm: ChatOllama,
    k: int = 4,
) -> BaseRetriever:
    if strategy == "similarity":
        return vectorstore.as_retriever(search_kwargs={"k": k})

    if strategy == "hybrid":
        bm25 = BM25Retriever.from_documents(chunks)
        bm25.k = k
        semantic = vectorstore.as_retriever(search_kwargs={"k": k})
        return EnsembleRetriever(retrievers=[bm25, semantic], weights=[0.4, 0.6])

    if strategy == "multi_query":
        base = vectorstore.as_retriever(search_kwargs={"k": k})
        return MultiQueryRetriever.from_llm(retriever=base, llm=llm)

    raise ValueError(
        f"Unknown retrieval strategy '{strategy}'. Available: {RETRIEVAL_STRATEGIES}"
    )


def rerank_documents(
    query: str,
    documents: list[Document],
    llm: ChatOllama,
    top_n: int = 3,
) -> list[Document]:
    """LLM-based relevance reranking (kept 100% local via ChatOllama instead
    of pulling in a separate cross-encoder dependency)."""
    chain = RERANK_GRADING_PROMPT | llm

    scored: list[tuple[float, Document]] = []
    for doc in documents:
        result = chain.invoke({"query": query, "document": doc.page_content[:1000]})
        try:
            score = float(result.content.strip())
        except ValueError:
            score = 0.5
        scored.append((score, doc))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [doc for _, doc in scored[:top_n]]
