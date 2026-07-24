"""
End-to-end orchestration test with fake models: no real Ollama server or
network access required. Verifies that chunking -> vector store -> retrieval
-> generation -> metrics -> HTML report all wire together correctly, which is
what CI can check without a local LLM available.
"""

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from ragbench import metrics, report, retrieval
from ragbench.corpus import GoldenQuestion
from ragbench.pipeline import PipelineContext, Variant, run_variant

DOCUMENTS = {
    "Article A": Document(
        page_content="The capital of France is Paris. Paris is known for the Eiffel Tower.",
        metadata={"title": "Article A", "paragraph_offsets": [0], "paragraph_lengths": [70]},
    ),
    "Article B": Document(
        page_content="Mount Everest is the tallest mountain on Earth, located in the Himalayas.",
        metadata={"title": "Article B", "paragraph_offsets": [0], "paragraph_lengths": [74]},
    ),
}

GOLDEN_QUESTIONS = [
    GoldenQuestion(
        qid="q1",
        question="What is the capital of France?",
        article_title="Article A",
        paragraph_index=0,
        is_impossible=False,
        gold_answer="Paris",
    ),
    GoldenQuestion(
        qid="q2",
        question="What is the tallest mountain?",
        article_title="Article B",
        paragraph_index=0,
        is_impossible=False,
        gold_answer="Mount Everest",
    ),
]


def test_run_variant_end_to_end_with_fake_models(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, "CHROMA_DIR", tmp_path / "chroma")

    llm = FakeListChatModel(responses=["Paris", "Mount Everest"])
    embeddings = DeterministicFakeEmbedding(size=32)
    context = PipelineContext(llm=llm, embeddings=embeddings)

    variant = Variant(
        name="test_variant",
        description="Fake-model smoke test variant.",
        chunking="small_precise",
        retrieval="similarity",
        rerank="none",
        generation="plain",
        k=2,
    )

    results = run_variant(variant, DOCUMENTS, GOLDEN_QUESTIONS, context)

    assert len(results) == 2
    assert {r.qid for r in results} == {"q1", "q2"}
    assert all(r.variant_name == "test_variant" for r in results)
    assert all(r.latency_seconds >= 0 for r in results)
    # generation output flows through untouched from the (fake) LLM
    assert {r.predicted_answer for r in results} == {"Paris", "Mount Everest"}


def test_full_report_pipeline_runs_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, "CHROMA_DIR", tmp_path / "chroma")

    llm = FakeListChatModel(responses=["Paris", "Mount Everest"])
    embeddings = DeterministicFakeEmbedding(size=32)
    context = PipelineContext(llm=llm, embeddings=embeddings)

    variant = Variant(
        name="test_variant",
        description="Fake-model smoke test variant.",
        chunking="small_precise",
        retrieval="similarity",
        rerank="none",
        generation="plain",
        k=2,
    )

    results = run_variant(variant, DOCUMENTS, GOLDEN_QUESTIONS, context)
    variant_metrics = metrics.aggregate_variant_metrics(results)

    report_data = {
        "generated_at": "test",
        "n_articles": len(DOCUMENTS),
        "n_questions": len(GOLDEN_QUESTIONS),
        "variants": [
            {
                "name": variant.name,
                "description": variant.description,
                "config": {},
                "metrics": variant_metrics,
                "results": [r.__dict__ for r in results],
            }
        ],
    }

    output_path = report.render_report(report_data, tmp_path / "report.html")

    assert output_path.exists()
    html_content = output_path.read_text(encoding="utf-8")
    assert "test_variant" in html_content
    assert "RAG Failure-Mode Benchmark Report" in html_content
