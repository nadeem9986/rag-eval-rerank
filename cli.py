"""python -m rag.cli "question" [--strategy hybrid+rerank] [--k 4] [--no-llm]"""
import argparse, json
from rag.ingest import load_chunks
from rag.retrievers import Retriever
from rag.answer import answer

def main():
    a = argparse.ArgumentParser(); a.add_argument("question"); a.add_argument("--strategy", default="hybrid+rerank", choices=Retriever.STRATEGIES)
    a.add_argument("--k", type=int, default=4); a.add_argument("--no-llm", action="store_true"); a = a.parse_args()
    r = Retriever(load_chunks()); hits = r.search(a.question, a.k, a.strategy)
    if a.no_llm:
        for i, c in enumerate(hits, 1): print(f"[{i}] {c['doc']} ({c['url']})\n{c['text'][:400]}\n")
    else:
        out = answer(a.question, hits); print(out["answer"]); print(json.dumps({k: out[k] for k in ("sources", "citations")}, indent=1))

if __name__ == "__main__":
    main()
