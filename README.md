# rag-eval-rerank

A small RAG system where retrieval is **measured**, not guessed. It compares four retrieval strategies on a hand-written
question set, then answers with numbered citations. Everything is free and runs on CPU (ONNX through `fastembed`), no API key for retrieval.

## What this is, in plain words

You have 10 legal documents. You ask a question, and the AI has to find the right paragraph before it can answer.
Finding that paragraph is the hard part: a bad search hands the model the wrong text and it answers confidently wrong.
This project runs four search methods on the same question, side by side, and measures on 31 test questions with
known answers which method actually finds the right paragraph most often:

- **bm25** matches the exact words
- **dense** matches the meaning (embeddings: text turned into number lists, closest meanings win)
- **hybrid** runs both and merges the rankings
- **hybrid+rerank** merges them, then a second model re-reads the top paragraphs against the question and sorts them again

The final answer cites its sources with numbers like [1], so every claim points at the paragraph it came from.
The [web UI](#web-ui) shows all of this live.

Explaining it to someone in 20 seconds: "I built a tool that compares four ways of searching documents for a
question-answering AI: keyword search, meaning-based search, a mix of both, and the mix plus a re-ranking step.
It runs all four on the same question and shows which one finds the right paragraph, and the final answer cites
its source."

![The web UI: four search methods answering one question](docs/ui.png)

Built on the corpus of [legal-ai-rag-assistant](https://github.com/nadeem9986/legal-ai-rag-assistant) (10 legaldesk.com pages).

## Pipeline

1. `rag/ingest.py` drops site boilerplate (a paragraph that repeats on 3 or more pages), then packs paragraphs into ~110-word chunks with one paragraph of overlap.
2. `rag/retrievers.py` has four strategies: `bm25`, `dense` (bge-small), `hybrid` (BM25 + dense fused with reciprocal rank fusion), `hybrid+rerank` (top 20 of hybrid re-scored by a cross-encoder, ms-marco-MiniLM).
3. `rag/evaluate.py` scores each strategy on `data/golden.json` (31 questions). A chunk counts as relevant only if it is from the expected page **and** contains the answer text, so "right page, wrong paragraph" is a miss.
4. `rag/answer.py` builds a prompt with numbered chunks, asks for `[n]` citations, and checks every citation points at a retrieved chunk.

## Results (31 questions, 137 chunks after cleaning, corpus from `scrape_corpus.py`)

| strategy | hit@1 | hit@3 | hit@5 | MRR | nDCG@5 | ms/query (1 CPU) |
|---|---|---|---|---|---|---|
| bm25 | 0.677 | 0.903 | 0.903 | 0.785 | 0.763 | 1 |
| dense | 0.903 | 0.968 | 0.968 | 0.935 | 0.890 | 12 |
| hybrid | 0.839 | 0.935 | 0.935 | 0.882 | 0.833 | 12 |
| hybrid+rerank | 0.935 | 1.000 | 1.000 | 0.968 | 0.945 | 1069 |

What this says, honestly:
- Dense beats BM25 by a wide margin on natural-language questions.
- The cross-encoder gives the best numbers on every metric (hit@3 0.97 to 1.00, hit@1 0.90 to 0.94) but costs about 100x the latency (1 s vs 12 ms per query on one CPU).
- Hybrid fusion did **not** beat dense here. With only 10 short pages BM25 adds noise. It tends to matter more on large corpora with rare keywords and IDs.
- 31 questions is small. One question is 3.2 points, so differences under about 6 points are noise. Treat this as a harness to re-run on your own corpus, not a benchmark.
- The pages change over time, so a later scrape can give different numbers. These numbers were measured on the scrape of 2026-12-01 (the `python -m rag.evaluate` run also compares against an uncleaned corpus and is slow on one CPU, a few minutes).

## Real answer check (not just retrieval)

`python usecases.py` runs 10 real questions through retrieve, rerank, answer with citations on Groq `openai/gpt-oss-20b`: 12 of 12 pass (re-run 2026-12-01 on `openai/gpt-oss-120b` after the 20b daily token cap ran out). 7 answerable questions (answer contains the expected fact and cites the right document, no invalid citations) and 3 unanswerable ones (capital gains rate, US tourist visa, Bengaluru weather), which all got "I don't have information on that". Edge inputs: empty or whitespace question, 3000-character question and a prompt-injection line all behaved safely; a Spanish question used to return "I don't have information" because the corpus and retriever are English; it is now translated to English before retrieval and answered in Spanish (`rag/answer.py: to_english`, case 11 in `usecases.py`, passes). Case 12 is a two-part question (answerable + weather). `gpt-oss-120b` writes citations as 【1】; `normalize_citations` rewrites them to [1] (found by the 120b run, 4 cases failed before the fix). The retrieval numbers above measure ranking only; this section measures the final answers.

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

## Web UI

```bash
python -m ui.server        # then open http://127.0.0.1:8001
```

Shows each step live: translation, the four strategies side by side with their scores, a rank matrix, the answer with clickable citations, and a Benchmark tab that runs the golden set. Set `LLM_PROVIDER` and the key as above to get answers.

How to read it: the four cards are the four methods, each with the paragraphs it found, best first, with the score
it gave each one. The table shows where every method ranked the same paragraph (1 is best). The answer at the bottom
is written from the method you picked, and each [n] in it jumps to the source it used.

## Limits

- The answer step was tested with the no-key `pollinations` endpoint on one question; answer quality on the full set is not measured, only retrieval.
- Not legal advice. The corpus is marketing pages from one site.
