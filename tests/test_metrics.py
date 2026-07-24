from ragbench import metrics
from ragbench.generation import REFUSAL_PHRASE
from ragbench.pipeline import QuestionResult


def test_normalize_answer_strips_articles_punctuation_and_case():
    assert metrics.normalize_answer("The Eiffel Tower.") == "eiffel tower"
    assert metrics.normalize_answer("an apple") == "apple"


def test_exact_match_ignores_surface_form_differences():
    assert metrics.exact_match_score("The Eiffel Tower", "eiffel tower")
    assert not metrics.exact_match_score("Big Ben", "Eiffel Tower")


def test_f1_score_partial_overlap():
    # "1889" is one of two tokens in the gold answer -> recall 1/2, precision 1/1
    score = metrics.f1_score("1889", "in 1889")
    assert 0.5 < score < 1.0


def test_f1_score_no_overlap_is_zero():
    assert metrics.f1_score("Paris", "London") == 0.0


def test_best_em_and_f1_take_max_over_alternatives():
    alts = ["Gustave Eiffel", "Eiffel"]
    assert metrics.best_em("eiffel", alts)
    assert metrics.best_f1("eiffel", alts) == 1.0


def test_is_abstention_detects_refusal_phrase():
    assert metrics.is_abstention(REFUSAL_PHRASE)
    assert metrics.is_abstention("I don't have enough information to answer that.")
    assert not metrics.is_abstention("The answer is Paris.")


def _make_result(**overrides) -> QuestionResult:
    defaults = dict(
        qid="q1",
        variant_name="v",
        question="Q?",
        gold_answer="Paris",
        alt_answers=[],
        is_impossible=False,
        predicted_answer="Paris",
        retrieved_hit=True,
        retrieved_rank=1,
        latency_seconds=0.1,
    )
    defaults.update(overrides)
    return QuestionResult(**defaults)


def test_aggregate_variant_metrics_scores_correct_answer_perfectly():
    results = [_make_result()]
    agg = metrics.aggregate_variant_metrics(results)
    assert agg["exact_match"] == 1.0
    assert agg["f1"] == 1.0
    assert agg["hit_rate"] == 1.0
    assert agg["mrr"] == 1.0


def test_aggregate_variant_metrics_rewards_correct_abstention():
    results = [
        _make_result(
            gold_answer=None,
            is_impossible=True,
            predicted_answer=REFUSAL_PHRASE,
            retrieved_hit=False,
            retrieved_rank=None,
        )
    ]
    agg = metrics.aggregate_variant_metrics(results)
    assert agg["abstention_rate"] == 1.0
    assert agg["hallucination_rate"] == 0.0
    assert agg["n_answerable"] == 0


def test_aggregate_variant_metrics_penalizes_hallucination_on_unanswerable():
    results = [
        _make_result(
            gold_answer=None,
            is_impossible=True,
            predicted_answer="The answer is 42.",
            retrieved_hit=False,
            retrieved_rank=None,
        )
    ]
    agg = metrics.aggregate_variant_metrics(results)
    assert agg["abstention_rate"] == 0.0
    assert agg["hallucination_rate"] == 1.0


def test_aggregate_variant_metrics_flags_false_refusal_on_answerable():
    results = [_make_result(predicted_answer=REFUSAL_PHRASE)]
    agg = metrics.aggregate_variant_metrics(results)
    assert agg["false_refusal_rate"] == 1.0
    assert agg["exact_match"] == 0.0
