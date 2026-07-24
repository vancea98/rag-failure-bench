"""
Generation strategies under benchmark: plain single-shot retrieve->generate,
and an agentic retrieve->grade->rewrite->retry loop (adapted from
fcc-production-rag-part-6/04_agentic_rag.py, swapped to ChatOllama).

Both strategies share one fixed refusal phrase so the hallucination/
abstention metric (metrics.py) can check for it with a simple substring
match instead of another LLM judgement call.
"""

from typing import Callable, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph

REFUSAL_PHRASE = "I don't have enough information in the provided context to answer this question."

GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a precise question-answering assistant. Answer the "
            "question using ONLY the provided context. Keep the answer short "
            "(a phrase or single sentence) and do not restate the question. "
            f"If the context does not contain the answer, respond with EXACTLY "
            f'this sentence and nothing else: "{REFUSAL_PHRASE}"',
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"),
    ]
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You rewrite search queries to improve document retrieval. The "
            "original query did not retrieve relevant documents. Rewrite it "
            "to be more specific or use different phrasing/synonyms. Output "
            "ONLY the rewritten query.",
        ),
        ("human", "Original query: {query}\n\nRewritten query:"),
    ]
)

GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a relevance grader. Given a query and a document, output "
            "ONLY a number between 0 and 1 rating how relevant the document is "
            "to answering the query.",
        ),
        ("human", "Query: {query}\n\nDocument: {document}\n\nRelevance score (0-1):"),
    ]
)


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def plain_generate(query: str, documents: list[Document], llm: ChatOllama) -> str:
    """Single-shot retrieve->generate, no self-correction."""
    chain = GENERATE_PROMPT | llm
    result = chain.invoke({"context": format_context(documents), "question": query})
    return result.content.strip()


# ---------------------------------------------------------------------------
# Agentic: retrieve -> grade -> [rewrite -> retry] -> generate
# ---------------------------------------------------------------------------


class RAGState(TypedDict):
    query: str
    rewritten_query: str
    documents: list[Document]
    generation: str
    relevance_score: float
    retry_count: int
    max_retries: int


def build_agentic_chain(
    retriever_fn: Callable[[str], list[Document]],
    llm: ChatOllama,
    max_retries: int = 2,
):
    """
    retriever_fn: a callable(query: str) -> list[Document] that already
    wraps whichever retrieval strategy (+ optional reranking) is under test
    for this pipeline variant.
    """

    def retrieve(state: RAGState) -> dict:
        query = state.get("rewritten_query") or state["query"]
        return {"documents": retriever_fn(query)}

    def grade(state: RAGState) -> dict:
        query = state["query"]
        documents = state["documents"]

        if not documents:
            return {"documents": [], "relevance_score": 0.0}

        chain = GRADE_PROMPT | llm
        scores = []
        for doc in documents:
            result = chain.invoke({"query": query, "document": doc.page_content[:1000]})
            try:
                scores.append(float(result.content.strip()))
            except ValueError:
                scores.append(0.5)

        relevant_docs = [d for d, s in zip(documents, scores) if s >= 0.5]
        avg_score = sum(scores) / len(scores)
        return {"documents": relevant_docs, "relevance_score": avg_score}

    def rewrite(state: RAGState) -> dict:
        chain = REWRITE_PROMPT | llm
        result = chain.invoke({"query": state["query"]})
        return {
            "rewritten_query": result.content.strip(),
            "retry_count": state.get("retry_count", 0) + 1,
        }

    def generate(state: RAGState) -> dict:
        answer = plain_generate(state["query"], state["documents"], llm)
        return {"generation": answer}

    def fallback(state: RAGState) -> dict:
        return {"generation": REFUSAL_PHRASE}

    def route(state: RAGState) -> Literal["rewrite", "generate", "fallback"]:
        relevance_score = state.get("relevance_score", 0)
        retry_count = state.get("retry_count", 0)
        max_r = state.get("max_retries", max_retries)
        documents = state.get("documents", [])

        if relevance_score >= 0.5 and documents:
            return "generate"
        if retry_count < max_r:
            return "rewrite"
        if documents:
            return "generate"
        return "fallback"

    workflow = StateGraph(RAGState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade", grade)
    workflow.add_node("rewrite", rewrite)
    workflow.add_node("generate", generate)
    workflow.add_node("fallback", fallback)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade")
    workflow.add_conditional_edges(
        "grade", route, {"rewrite": "rewrite", "generate": "generate", "fallback": "fallback"}
    )
    workflow.add_edge("rewrite", "retrieve")
    workflow.add_edge("generate", END)
    workflow.add_edge("fallback", END)

    return workflow.compile()


def agentic_generate(
    query: str,
    retriever_fn: Callable[[str], list[Document]],
    llm: ChatOllama,
    max_retries: int = 2,
) -> tuple[str, list[Document]]:
    app = build_agentic_chain(retriever_fn, llm, max_retries=max_retries)
    result = app.invoke(
        {
            "query": query,
            "rewritten_query": "",
            "documents": [],
            "generation": "",
            "relevance_score": 0.0,
            "retry_count": 0,
            "max_retries": max_retries,
        }
    )
    return result["generation"], result["documents"]
