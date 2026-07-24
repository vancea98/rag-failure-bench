# rag-failure-bench

A benchmark harness that measures RAG's classic failure modes empirically —
by running the *same* corpus and questions through several pipeline
variants and comparing objective metrics, instead of eyeballing a couple of
example answers.

Every component runs **100% locally via [Ollama](https://ollama.com)**. No
API keys, no cloud calls, no bill — clone it, `ollama pull` two small
models, and run the benchmark yourself.

> Built after working through Paulo Dichone's *Production RAG* course. The
> course's central framing — that most RAG projects fail for one of five
> repeatable reasons — is treated here as a hypothesis to test, not just a
> slide.

## The 5 failure modes, and how this benchmark tests each one

| # | Failure mode | What it looks like | Variant that isolates the fix |
|---|---|---|---|
| 1 | **Bad chunking** | Wrong context retrieved, answers split across chunk boundaries | `baseline_naive` (1500-char, no overlap) vs `fixed_chunking` (500/50 recursive) |
| 2 | **Embedding mismatch** | Query vocabulary doesn't match document vocabulary | `fixed_chunking` (plain similarity) vs `multi_query` (LLM query reformulation) |
| 3 | **Retrieval noise** | Top-k is full of near-misses | `fixed_chunking` (similarity) vs `hybrid_retrieval` (BM25 + vector ensemble) |
| 4 | **Context overflow** | Too many/too-long chunks stuffed into the prompt | `hybrid_retrieval` vs `reranked` (LLM relevance rerank narrows context) |
| 5 | **Hallucination** | Model answers confidently even when the context doesn't contain the answer | `reranked` vs `agentic_full` (retrieve→grade→rewrite→retry loop with explicit abstention) |

Each row is a controlled A/B: only one stage changes between the two named
variants, so a metric delta can be attributed to that specific fix.

## Corpus: SQuAD 2.0

The benchmark runs against [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/)
(downloaded directly from the public Stanford source — also mirrored on
[Kaggle](https://www.kaggle.com/datasets/stanfordu/stanfordu-squad2) if you'd
rather pull it from there). Paragraphs are regrouped by article into full
multi-paragraph documents so chunking and retrieval-noise decisions actually
matter, instead of benchmarking against isolated single paragraphs.

Two things make SQuAD 2.0 a good fit for an *objective* benchmark rather
than an LLM-judged one:
- Every answerable question ships a verified gold answer span, so
  correctness is scored with the standard SQuAD exact-match / token-F1
  algorithm — no LLM-as-judge subjectivity in the headline metric.
- ~1/3 of questions are deliberately **unanswerable**, which is a built-in,
  objective test of the hallucination failure mode: does the pipeline
  correctly say "I don't know," or does it confidently make something up?

## Architecture

```mermaid
flowchart LR
    A[SQuAD 2.0 dev set] --> B[Regroup by article]
    B --> C[Golden question set\nquestion + gold answer + is_impossible]
    B --> D[Chunking strategy]
    D --> E[Chroma vector store\ncached per strategy]
    E --> F[Retrieval strategy\nsimilarity / hybrid / multi-query]
    F --> G{Rerank?}
    G -->|llm_rerank| H[LLM relevance grading]
    G -->|none| I[Generation]
    H --> I
    I -->|plain| J[Single-shot answer]
    I -->|agentic| K[retrieve→grade→rewrite→retry loop]
    C --> L[Metrics: EM/F1, hit-rate/MRR,\nabstention rate, latency]
    J --> L
    K --> L
    L --> M[Self-contained HTML report]
```

## Example results

From a real local run — 10 SQuAD articles, 40 questions (mixed
answerable/unanswerable), `llama3` + `nomic-embed-text` on Ollama. The full
interactive report is committed at [`results/report.html`](results/report.html);
open it directly for the charts and per-variant breakdown.

| Variant | Exact Match | Token F1 | Hit Rate | MRR | Correct Abstention | False Refusal | Mean Latency |
|---|---|---|---|---|---|---|---|
| `baseline_naive` | 0.14 | 0.22 | 0.23 | 0.17 | 0.92 | 0.54 | 0.9s |
| `fixed_chunking` | 0.07 | 0.20 | 0.28 | 0.25 | 0.75 | 0.57 | 0.4s |
| `hybrid_retrieval` | 0.29 | 0.49 | 0.75 | 0.34 | 0.50 | 0.21 | 0.7s |
| `multi_query` | 0.14 | 0.24 | 0.35 | 0.05 | 0.83 | 0.54 | 2.5s |
| `reranked` | 0.36 | 0.56 | 0.72 | 0.64 | 0.33 | 0.21 | 2.6s |
| `agentic_full` | **0.39** | **0.57** | 0.65 | 0.59 | 0.67 | 0.21 | 5.2s |

Takeaways that surprised me enough to write down:

- **Chunking alone barely moved anything.** Going from 1500-char/no-overlap to
  500/50-overlap chunks improved hit-rate only marginally (0.23 → 0.28) and F1
  didn't move. Chunking is necessary but nowhere near sufficient — the
  retrieval strategy on top of it mattered far more (0.28 → 0.75 hit-rate
  going from `fixed_chunking` to `hybrid_retrieval`).
- **Naive chunking doesn't just retrieve the wrong thing — it makes the model
  over-refuse.** `baseline_naive`'s false-refusal rate (incorrectly abstaining
  on *answerable* questions) was 0.54, more than double `hybrid_retrieval`'s
  0.21. Oversized, noisy chunks apparently make "answer only from context, or
  say you don't know" prompts trigger the refusal branch even when the answer
  technically is in there somewhere. That's a failure mode the course's
  "hallucination" framing doesn't quite capture — it's the opposite failure
  (excess caution), caused by the same root cause (bad chunking).
- **Multi-query reformulation underperformed hybrid search here** (MRR 0.05
  vs 0.34) — a good reminder that "the fix" for embedding mismatch isn't
  universal; it depends on whether the local LLM's reformulated queries
  actually drift toward the corpus's vocabulary or away from it.
- **Reranking traded a little recall for a lot of precision**: hit-rate
  dropped slightly (0.75 → 0.72) but F1 jumped (0.49 → 0.56) — fewer, more
  relevant chunks in context beat more chunks with more noise.
- **The agentic retry loop roughly doubled correct abstention** over the
  non-agentic `reranked` pipeline (0.33 → 0.67) while still posting the best
  EM/F1 — at the cost of being ~2x slower per question. That's the
  hallucination fix actually showing up in the numbers, not just the prompt.

Run it yourself (numbers will vary with your hardware/model choice) — see below.

## Quick start

```bash
# 1. Install deps
uv sync

# 2. Pull the local models (adjust names below if you use different ones)
ollama pull llama3
ollama pull nomic-embed-text

# 3. Build the reproducible golden question set (downloads SQuAD 2.0 once)
uv run ragbench build-corpus --n-articles 10 --sample-size 40

# 4. Run every variant and generate the report
uv run ragbench run --n-articles 10 --sample-size 40
```

Open `results/report.html` in a browser. No server required — it's a single
static file with inline SVG charts.

Models are configurable via environment variables if you'd rather use
something other than `llama3` / `nomic-embed-text`:

```bash
export OLLAMA_GEN_MODEL=qwen2.5:7b
export OLLAMA_EMBED_MODEL=nomic-embed-text
```

## Adding a new variant

Variants are declared in [`configs/variants.yaml`](configs/variants.yaml) —
adding one is a YAML block, not new code:

```yaml
  - name: my_variant
    description: "What this isolates."
    chunking: recursive_overlap   # naive_large | recursive_overlap | small_precise
    retrieval: hybrid             # similarity | hybrid | multi_query
    rerank: llm_rerank            # none | llm_rerank
    generation: agentic           # plain | agentic
    k: 6
    top_n: 3
    max_retries: 2
```

## Project layout

```
src/ragbench/
  corpus.py      # download SQuAD 2.0, regroup into documents, sample golden set
  chunking.py    # naive_large / recursive_overlap / small_precise
  retrieval.py   # similarity / hybrid (BM25+vector) / multi_query + LLM rerank
  generation.py  # plain single-shot vs agentic retrieve-grade-rewrite-retry (LangGraph)
  pipeline.py    # composes a named variant end-to-end, caches chunks/vector stores
  metrics.py     # SQuAD-style EM/F1, retrieval hit-rate/MRR, abstention rate, latency
  runner.py      # executes variant x question matrix, writes raw results
  report.py      # renders the self-contained HTML report
  cli.py         # `ragbench build-corpus` / `ragbench run`
configs/variants.yaml
tests/           # pytest suite; runs fully offline (fake LLM/embeddings), no Ollama needed
```

## Testing

```bash
uv run pytest
```

The test suite (including a full run-variant → metrics → HTML-report
integration test) uses `FakeListChatModel` and `DeterministicFakeEmbedding`
from `langchain_core`, so it runs in CI without a local model or network
access. Only the actual benchmark run (`ragbench run`) needs a live Ollama
instance.

## License

MIT — see [LICENSE](LICENSE).
