"""
Renders a single self-contained HTML report (inline CSS, no external
CDN/JS) from benchmark results: a variant comparison table, bar charts per
metric, and a "failure mode spotlight" that explicitly names which variant
swap fixed which of the course's 5 RAG failure modes and by how much.
"""

import html
from pathlib import Path

METRIC_LABELS = {
    "exact_match": "Exact Match",
    "f1": "Token F1",
    "hit_rate": "Retrieval Hit Rate",
    "mrr": "MRR",
    "abstention_rate": "Correct Abstention Rate",
    "false_refusal_rate": "False Refusal Rate",
    "mean_latency_s": "Mean Latency (s)",
}

# (variant_a, variant_b, failure mode label, metric keys to highlight)
SPOTLIGHT_COMPARISONS = [
    ("baseline_naive", "fixed_chunking", "Bad Chunking", ["f1", "hit_rate"]),
    ("fixed_chunking", "hybrid_retrieval", "Retrieval Noise", ["hit_rate", "mrr"]),
    ("hybrid_retrieval", "multi_query", "Embedding Mismatch", ["hit_rate", "mrr"]),
    ("hybrid_retrieval", "reranked", "Context Overflow", ["f1", "false_refusal_rate"]),
    ("reranked", "agentic_full", "Hallucination", ["abstention_rate", "f1"]),
]


def _fmt(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.2f}"
    return html.escape(str(value))


def _bar_chart_svg(variant_names: list[str], values: list[float], title: str) -> str:
    width, row_height, left_pad = 640, 28, 200
    max_value = max(values) if values and max(values) > 0 else 1.0
    height = row_height * len(variant_names) + 40

    bars = []
    for i, (name, value) in enumerate(zip(variant_names, values)):
        y = 30 + i * row_height
        bar_width = max(2, (value / max_value) * (width - left_pad - 60))
        bars.append(
            f'<text x="0" y="{y + 14}" class="bar-label">{html.escape(name)}</text>'
            f'<rect x="{left_pad}" y="{y}" width="{bar_width:.1f}" height="18" class="bar" />'
            f'<text x="{left_pad + bar_width + 6}" y="{y + 14}" class="bar-value">{value:.2f}</text>'
        )

    return f"""
    <div class="chart">
      <h3>{html.escape(title)}</h3>
      <svg viewBox="0 0 {width} {height}" width="100%" height="{height}">
        {''.join(bars)}
      </svg>
    </div>
    """


def _comparison_table(variants: list[dict]) -> str:
    metric_keys = list(METRIC_LABELS.keys())
    header = "".join(f"<th>{METRIC_LABELS[k]}</th>" for k in metric_keys)
    rows = []
    for v in variants:
        cells = "".join(f"<td>{_fmt(v['metrics'].get(k))}</td>" for k in metric_keys)
        rows.append(
            f"<tr><td class='variant-name'>{html.escape(v['name'])}"
            f"<div class='variant-desc'>{html.escape(v['description'])}</div></td>{cells}</tr>"
        )
    return f"""
    <table class="comparison">
      <thead><tr><th>Variant</th>{header}</tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
    """


def _spotlight_section(variants_by_name: dict) -> str:
    cards = []
    for a_name, b_name, failure_mode, keys in SPOTLIGHT_COMPARISONS:
        if a_name not in variants_by_name or b_name not in variants_by_name:
            continue
        a = variants_by_name[a_name]["metrics"]
        b = variants_by_name[b_name]["metrics"]

        deltas = []
        for k in keys:
            va, vb = a.get(k), b.get(k)
            if va is None or vb is None:
                continue
            delta = vb - va
            sign = "+" if delta >= 0 else ""
            deltas.append(f"{METRIC_LABELS[k]}: {sign}{delta:.2f}")

        cards.append(
            f"""
            <div class="spotlight-card">
              <h4>{html.escape(failure_mode)}</h4>
              <p class="spotlight-path">{html.escape(a_name)} &rarr; {html.escape(b_name)}</p>
              <ul>{''.join(f'<li>{html.escape(d)}</li>' for d in deltas)}</ul>
            </div>
            """
        )
    return "".join(cards)


def render_report(report_data: dict, output_path: Path) -> Path:
    variants = report_data["variants"]
    variants_by_name = {v["name"]: v for v in variants}
    names = [v["name"] for v in variants]

    charts = "".join(
        _bar_chart_svg(names, [v["metrics"].get(key, 0) or 0 for v in variants], label)
        for key, label in METRIC_LABELS.items()
        if key != "mean_latency_s"
    )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>RAG Failure-Mode Benchmark Report</title>
<style>
  :root {{
    color-scheme: light dark;
    --bg: #0f1117; --fg: #e6e6e6; --card: #1a1d27; --accent: #6ea8fe; --border: #2b2f3a;
  }}
  @media (prefers-color-scheme: light) {{
    :root {{ --bg: #f7f7f9; --fg: #1a1a1a; --card: #ffffff; --accent: #2f5fd1; --border: #e1e1e6; }}
  }}
  body {{ background: var(--bg); color: var(--fg); font-family: -apple-system, Segoe UI, Roboto, sans-serif;
          margin: 0; padding: 2rem; line-height: 1.5; }}
  h1 {{ margin-bottom: 0.2rem; }}
  .subtitle {{ color: #888; margin-top: 0; }}
  table.comparison {{ border-collapse: collapse; width: 100%; margin: 1.5rem 0; font-size: 0.85rem; }}
  table.comparison th, table.comparison td {{ border: 1px solid var(--border); padding: 0.5rem 0.6rem; text-align: right; }}
  table.comparison th:first-child, table.comparison td:first-child {{ text-align: left; }}
  .variant-name {{ font-weight: 600; }}
  .variant-desc {{ font-weight: 400; font-size: 0.75rem; color: #888; max-width: 260px; }}
  .chart {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 1rem 1.5rem; margin-bottom: 1.5rem; }}
  .chart h3 {{ margin-top: 0; }}
  .bar {{ fill: var(--accent); }}
  .bar-label {{ font-size: 12px; fill: var(--fg); }}
  .bar-value {{ font-size: 12px; fill: var(--fg); }}
  .spotlight {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 1rem; margin: 1.5rem 0; }}
  .spotlight-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 1rem; }}
  .spotlight-card h4 {{ margin: 0 0 0.3rem 0; color: var(--accent); }}
  .spotlight-path {{ font-size: 0.8rem; color: #888; margin: 0 0 0.5rem 0; }}
  .spotlight-card ul {{ margin: 0; padding-left: 1.1rem; font-size: 0.85rem; }}
  section {{ margin-bottom: 2.5rem; }}
</style>
</head>
<body>
  <h1>RAG Failure-Mode Benchmark Report</h1>
  <p class="subtitle">
    Generated {html.escape(report_data.get("generated_at", ""))} &middot;
    {report_data.get("n_articles", "?")} articles &middot;
    {report_data.get("n_questions", "?")} questions &middot;
    100% local inference via Ollama
  </p>

  <section>
    <h2>Variant Comparison</h2>
    {_comparison_table(variants)}
  </section>

  <section>
    <h2>Failure Mode Spotlight</h2>
    <p>Each card isolates one change from the course's "5 RAG failure modes" and shows its measured effect.</p>
    <div class="spotlight">
      {_spotlight_section(variants_by_name)}
    </div>
  </section>

  <section>
    <h2>Metric Charts</h2>
    {charts}
  </section>
</body>
</html>
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path
