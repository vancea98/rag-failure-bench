"""
Objective scoring for benchmark results — no LLM judge involved.

Answer correctness uses the standard SQuAD normalize/EM/F1 algorithm (the
same one used to score the original SQuAD leaderboard), so results are
comparable to a well-known baseline instead of an ad-hoc heuristic.
"""

import re
import string
from collections import Counter

from ragbench.generation import REFUSAL_PHRASE
from ragbench.pipeline import QuestionResult

ABSTENTION_MARKER = "don't have enough information"


def normalize_answer(s: str) -> str:
    """Lowercase, remove punctuation/articles, collapse whitespace — the
    standard SQuAD normalization so scores are comparable to published
    baselines."""

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def exact_match_score(prediction: str, gold: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(gold)


def f1_score(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def best_em(prediction: str, gold_answers: list[str]) -> bool:
    return any(exact_match_score(prediction, gold) for gold in gold_answers)


def best_f1(prediction: str, gold_answers: list[str]) -> float:
    if not gold_answers:
        return 0.0
    return max(f1_score(prediction, gold) for gold in gold_answers)


def is_abstention(prediction: str) -> bool:
    """Substring match against the refusal phrase both generation strategies
    are prompted to use verbatim when the context lacks the answer."""
    return ABSTENTION_MARKER in prediction.lower() or REFUSAL_PHRASE.lower() in prediction.lower()


def aggregate_variant_metrics(results: list[QuestionResult]) -> dict:
    answerable = [r for r in results if not r.is_impossible]
    unanswerable = [r for r in results if r.is_impossible]

    em_scores = [best_em(r.predicted_answer, [r.gold_answer, *r.alt_answers]) for r in answerable]
    f1_scores = [best_f1(r.predicted_answer, [r.gold_answer, *r.alt_answers]) for r in answerable]

    hits = [r.retrieved_hit for r in results]
    reciprocal_ranks = [1 / r.retrieved_rank if r.retrieved_hit else 0 for r in results]

    hallucinations = [is_abstention(r.predicted_answer) for r in unanswerable]
    false_refusals = [is_abstention(r.predicted_answer) for r in answerable]

    latencies = sorted(r.latency_seconds for r in results)
    p95_index = max(0, int(len(latencies) * 0.95) - 1)

    def safe_mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {
        "n_questions": len(results),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "exact_match": safe_mean(em_scores),
        "f1": safe_mean(f1_scores),
        "hit_rate": safe_mean(hits),
        "mrr": safe_mean(reciprocal_ranks),
        "abstention_rate": safe_mean(hallucinations),
        "hallucination_rate": 1 - safe_mean(hallucinations) if unanswerable else None,
        "false_refusal_rate": safe_mean(false_refusals),
        "mean_latency_s": safe_mean(latencies),
        "p95_latency_s": latencies[p95_index] if latencies else 0.0,
    }
