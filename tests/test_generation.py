from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from ragbench import generation


def test_plain_generate_returns_llm_output_stripped():
    llm = FakeListChatModel(responses=["  Paris  "])
    docs = [Document(page_content="Paris is the capital of France.")]

    answer = generation.plain_generate("What is the capital of France?", docs, llm)

    assert answer == "Paris"


def test_agentic_generate_happy_path_generates_on_first_try():
    # grade() scores the single doc 0.9 (relevant) -> route goes straight to generate
    llm = FakeListChatModel(responses=["0.9", "Paris"])
    relevant_doc = Document(page_content="Paris is the capital of France.")

    def retriever_fn(query: str):
        return [relevant_doc]

    answer, docs = generation.agentic_generate(
        "What is the capital of France?", retriever_fn, llm, max_retries=2
    )

    assert answer == "Paris"
    assert docs == [relevant_doc]


def test_agentic_generate_falls_back_after_exhausting_retries():
    # retriever never finds anything -> grade short-circuits to score 0 without
    # calling the LLM -> two rewrite calls get consumed -> fallback fires
    llm = FakeListChatModel(responses=["rewritten query 1", "rewritten query 2"])

    def retriever_fn(query: str):
        return []

    answer, docs = generation.agentic_generate(
        "Unanswerable question?", retriever_fn, llm, max_retries=2
    )

    assert answer == generation.REFUSAL_PHRASE
    assert docs == []
