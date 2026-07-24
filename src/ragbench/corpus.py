"""
Corpus preparation: download SQuAD 2.0, regroup paragraphs into full
multi-paragraph documents per article, and sample a reproducible golden
question set (mixed answerable / unanswerable) for the benchmark.

SQuAD 2.0 ships verified gold answers and an `is_impossible` flag on
unanswerable questions, which is exactly the ground truth we need to score
pipelines objectively (exact-match/F1) and to test the hallucination failure
mode (does the pipeline correctly abstain instead of guessing?).
"""

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import requests
from langchain_core.documents import Document

SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_PATH = DATA_DIR / "raw" / "dev-v2.0.json"
GOLDEN_SET_PATH = DATA_DIR / "golden_set.json"


@dataclass
class GoldenQuestion:
    """One benchmark question with its ground truth."""

    qid: str
    question: str
    article_title: str
    paragraph_index: int  # which paragraph within the article holds the answer
    is_impossible: bool
    gold_answer: str | None = None
    alt_answers: list[str] = field(default_factory=list)


def download_squad(force: bool = False) -> Path:
    """Download the public SQuAD 2.0 dev set (no auth needed)."""
    if RAW_PATH.exists() and not force:
        return RAW_PATH

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(SQUAD_URL, timeout=60)
    response.raise_for_status()
    RAW_PATH.write_bytes(response.content)
    return RAW_PATH


def load_articles(raw_path: Path = RAW_PATH) -> list[dict]:
    """Load the raw SQuAD JSON as a list of per-article dicts."""
    with open(raw_path, encoding="utf-8") as f:
        squad = json.load(f)
    return squad["data"]


def build_documents(articles: list[dict]) -> dict[str, Document]:
    """
    Regroup each article's paragraphs into one multi-paragraph Document.

    Single SQuAD paragraphs are too short to exercise chunking or retrieval
    noise meaningfully. Concatenating all paragraphs of an article back into
    one document (with recorded paragraph offsets) gives realistic
    multi-thousand-character documents where chunking strategy actually
    matters, while still letting us map an answer back to its source
    paragraph for retrieval hit-rate scoring.
    """
    documents: dict[str, Document] = {}

    for article in articles:
        title = article["title"]
        paragraph_texts = [p["context"] for p in article["paragraphs"]]

        # Track the character offset each paragraph starts at within the
        # concatenated document, so we can later tell which paragraph a
        # retrieved chunk overlaps with.
        offsets = []
        pos = 0
        for text in paragraph_texts:
            offsets.append(pos)
            pos += len(text) + 2  # matches the "\n\n" joiner below

        full_text = "\n\n".join(paragraph_texts)

        documents[title] = Document(
            page_content=full_text,
            metadata={
                "title": title,
                "paragraph_offsets": offsets,
                "paragraph_lengths": [len(t) for t in paragraph_texts],
            },
        )

    return documents


def paragraph_index_for_offset(document: Document, char_offset: int) -> int:
    """Given a character offset into a regrouped document, find which
    original paragraph it falls in."""
    offsets = document.metadata["paragraph_offsets"]
    lengths = document.metadata["paragraph_lengths"]

    for i, (start, length) in enumerate(zip(offsets, lengths)):
        if start <= char_offset < start + length:
            return i
    return len(offsets) - 1


def build_golden_set(
    articles: list[dict],
    documents: dict[str, Document],
    sample_size: int = 40,
    seed: int = 42,
    unanswerable_fraction: float = 0.3,
) -> list[GoldenQuestion]:
    """
    Sample a reproducible set of questions across a handful of articles,
    keeping a meaningful fraction unanswerable so the hallucination /
    abstention metric has something to measure.
    """
    rng = random.Random(seed)

    answerable: list[GoldenQuestion] = []
    unanswerable: list[GoldenQuestion] = []

    for article in articles:
        title = article["title"]
        document = documents[title]

        for para_idx, paragraph in enumerate(article["paragraphs"]):
            para_offset = document.metadata["paragraph_offsets"][para_idx]

            for qa in paragraph["qas"]:
                is_impossible = qa.get("is_impossible", False)
                answers = qa.get("answers") or qa.get("plausible_answers") or []

                gq = GoldenQuestion(
                    qid=qa["id"],
                    question=qa["question"],
                    article_title=title,
                    paragraph_index=para_idx,
                    is_impossible=is_impossible,
                    gold_answer=(answers[0]["text"] if answers and not is_impossible else None),
                    alt_answers=[a["text"] for a in answers] if not is_impossible else [],
                )
                (unanswerable if is_impossible else answerable).append(gq)

    n_unanswerable = round(sample_size * unanswerable_fraction)
    n_answerable = sample_size - n_unanswerable

    rng.shuffle(answerable)
    rng.shuffle(unanswerable)

    selected = answerable[:n_answerable] + unanswerable[:n_unanswerable]
    rng.shuffle(selected)
    return selected


def sample_articles(articles: list[dict], n_articles: int, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    pool = list(articles)
    rng.shuffle(pool)
    return pool[:n_articles]


def prepare_golden_set(
    n_articles: int = 10,
    sample_size: int = 40,
    seed: int = 42,
    force_download: bool = False,
    force_rebuild: bool = False,
) -> tuple[dict[str, Document], list[GoldenQuestion]]:
    """
    End-to-end: download SQuAD if needed, regroup into documents, sample a
    golden question set, and cache the golden set to disk for reproducible
    re-runs without re-parsing the source file.
    """
    if GOLDEN_SET_PATH.exists() and not force_rebuild:
        cached = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))
        articles = sample_articles(
            load_articles(download_squad(force=force_download)),
            n_articles=cached["n_articles"],
            seed=cached["seed"],
        )
        documents = build_documents(articles)
        golden = [GoldenQuestion(**q) for q in cached["questions"]]
        return documents, golden

    raw_path = download_squad(force=force_download)
    all_articles = load_articles(raw_path)
    articles = sample_articles(all_articles, n_articles=n_articles, seed=seed)
    documents = build_documents(articles)
    golden = build_golden_set(articles, documents, sample_size=sample_size, seed=seed)

    GOLDEN_SET_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_SET_PATH.write_text(
        json.dumps(
            {
                "n_articles": n_articles,
                "seed": seed,
                "articles": sorted(documents.keys()),
                "questions": [q.__dict__ for q in golden],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return documents, golden
