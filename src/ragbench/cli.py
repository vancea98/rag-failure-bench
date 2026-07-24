"""
CLI entry point.

    uv run ragbench build-corpus
    uv run ragbench run --sample-size 40 --output results/report.html
"""

from pathlib import Path
from typing import Optional

import typer

from ragbench.corpus import prepare_golden_set
from ragbench.report import render_report
from ragbench.runner import run_benchmark

app = typer.Typer(help="Benchmark RAG pipeline variants against the 5 classic failure modes.")

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "variants.yaml"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "results" / "report.html"


@app.command("build-corpus")
def build_corpus(
    n_articles: int = typer.Option(10, help="Number of SQuAD articles to sample."),
    sample_size: int = typer.Option(40, help="Number of golden questions to sample."),
    seed: int = typer.Option(42, help="Random seed for reproducible sampling."),
    force: bool = typer.Option(False, help="Re-download and rebuild even if cached."),
):
    """Download SQuAD 2.0 and build the reproducible golden question set."""
    documents, golden = prepare_golden_set(
        n_articles=n_articles,
        sample_size=sample_size,
        seed=seed,
        force_download=force,
        force_rebuild=force,
    )
    n_impossible = sum(1 for q in golden if q.is_impossible)
    typer.echo(f"Built corpus: {len(documents)} articles, {len(golden)} questions "
               f"({n_impossible} unanswerable, {len(golden) - n_impossible} answerable).")


@app.command("run")
def run(
    config: Path = typer.Option(DEFAULT_CONFIG, help="Path to variants.yaml."),
    output: Path = typer.Option(DEFAULT_OUTPUT, help="Path to write the HTML report."),
    n_articles: int = typer.Option(10, help="Number of SQuAD articles to sample."),
    sample_size: int = typer.Option(40, help="Number of golden questions to sample."),
    seed: int = typer.Option(42, help="Random seed for reproducible sampling."),
    force_rebuild_corpus: bool = typer.Option(False, help="Rebuild the golden set from scratch."),
):
    """Run every configured variant against the golden question set and
    render a comparison HTML report. Requires a running local Ollama
    instance with the configured models pulled."""
    report_data = run_benchmark(
        config_path=config,
        n_articles=n_articles,
        sample_size=sample_size,
        seed=seed,
        force_rebuild_corpus=force_rebuild_corpus,
    )
    report_path = render_report(report_data, output)
    typer.echo(f"\nReport written to {report_path}")


if __name__ == "__main__":
    app()
