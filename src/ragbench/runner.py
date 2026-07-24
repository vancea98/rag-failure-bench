"""
Executes every (variant x question) pair, aggregates metrics per variant,
and persists raw results for reproducibility.
"""

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from ragbench import metrics
from ragbench.corpus import prepare_golden_set
from ragbench.pipeline import PipelineContext, load_variants, run_variant

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def run_benchmark(
    config_path: Path,
    n_articles: int = 10,
    sample_size: int = 40,
    seed: int = 42,
    force_rebuild_corpus: bool = False,
) -> dict:
    documents, golden_questions = prepare_golden_set(
        n_articles=n_articles,
        sample_size=sample_size,
        seed=seed,
        force_rebuild=force_rebuild_corpus,
    )
    variants = load_variants(config_path)
    context = PipelineContext()

    report_data: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_articles": len(documents),
        "n_questions": len(golden_questions),
        "variants": [],
    }

    for variant in variants:
        print(f"\n=== Running variant: {variant.name} ===")
        results = run_variant(variant, documents, golden_questions, context)
        variant_metrics = metrics.aggregate_variant_metrics(results)

        print(
            f"  EM={variant_metrics['exact_match']:.2f} "
            f"F1={variant_metrics['f1']:.2f} "
            f"HitRate={variant_metrics['hit_rate']:.2f} "
            f"Abstention={variant_metrics['abstention_rate']:.2f}"
        )

        report_data["variants"].append(
            {
                "name": variant.name,
                "description": variant.description,
                "config": {
                    "chunking": variant.chunking,
                    "retrieval": variant.retrieval,
                    "rerank": variant.rerank,
                    "generation": variant.generation,
                },
                "metrics": variant_metrics,
                "results": [asdict(r) for r in results],
            }
        )

    RESULTS_DIR.joinpath("raw").mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw_path = RESULTS_DIR / "raw" / f"{timestamp}.json"
    raw_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    print(f"\nRaw results written to {raw_path}")

    return report_data
