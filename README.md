# rag-eval-rerank

A small RAG system where retrieval is **measured**, not guessed. It compares four retrieval strategies on a hand-written
question set, then answers with numbered citations. Everything is free and runs on CPU (ONNX through `fastembed`), no API key for retrieval.

Built on the corpus of [legal-ai-rag-assistant](https://github.com/nadeem9986/legal-ai-rag-assistant) (10 legaldesk.com pages).

## Pipeline

1. `rag/ingest.py` drops site boilerplate (a paragraph that repeats on 3 or more pages), then packs paragraphs into ~110-word chunks with one paragraph of overlap.
2. `rag/retrievers.py` has four strategies: `bm25`, `dense` (bge-small), `hybrid` (BM25 + dense fused with reciprocal rank fusion), `hybrid+rerank` (top 20 of hybrid re-scored by a cross-encoder, ms-marco-MiniLM).
3. `rag/evaluate.py` scores each strategy on `data/golden.json` (31 questions). A chunk counts as relevant only if it is from the expected page **and** contains the answer text, so "right page, wrong paragraph" is a miss.
4. `rag/answer.py` builds a prompt with numbered chunks, asks for `[n]` citations, and checks every citation points at a retrieved chunk.

## Results (31 questions, 137 chunks after cleaning)

| strategy | hit@1 | hit@3 | hit@5 | MRR | nDCG@5 | ms/query (1 CPU) |
|---|---|---|---|---|---|---|
| bm25 | 0.613 | 0.806 | 0.806 | 0.704 | 0.689 | 0 |
| dense | 0.839 | 0.871 | 0.871 | 0.855 | 0.806 | 11 |
| hybrid | 0.774 | 0.839 | 0.839 | 0.801 | 0.749 | 11 |
| hybrid+rerank | 0.806 | 0.903 | 0.903 | 0.849 | 0.835 | 1151 |

What this says, honestly:
- Dense beats BM25 by a wide margin on natural-language questions.
- The cross-encoder is the only thing that raised hit@3/hit@5 (0.87 to 0.90), but it costs about 100x the latency and did not beat dense on hit@1 or MRR.
- Hybrid fusion did **not** help here. With only 10 short pages BM25 adds noise. It tends to matter more on large corpora with rare keywords and IDs.
- 31 questions is small. One question is 3.2 points, so differences under about 6 points are noise. Treat this as a harness to re-run on your own corpus, not a benchmark.
- Boilerplate removal helped dense (0.806 to 0.839 hit@1) but not BM25 (see `results.md` for the uncleaned run).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.10+
pip install -r requirements.txt
python scrape_corpus.py                                # writes data/docs.json (git-ignored, third-party text)
python -m rag.evaluate                                 # prints the table, writes results.md
python -m rag.cli "Can a registered gift deed be cancelled later?" --no-llm     # retrieval only
LLM_PROVIDER=groq GROQ_API_KEY=... python -m rag.cli "Can a registered gift deed be cancelled later?"
pytest
```

LLM providers (all free tiers, see `rag/llm.py`): `groq`, `gemini`, `ollama` (local), `pollinations` (no key, public endpoint, do not send private data). Free-tier limits change, check each provider's page.

First run downloads two small models (about 130 MB) from Hugging Face. Needs about 1 GB RAM.

## Limits

- The answer step was tested with the no-key `pollinations` endpoint on one question; answer quality on the full set is not measured, only retrieval.
- Not legal advice. The corpus is marketing pages from one site.
