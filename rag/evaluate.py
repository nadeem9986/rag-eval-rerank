"""Score every retrieval strategy on data/golden.json. A retrieved chunk is relevant when it comes from the
expected document AND matches the answer pattern (so a chunk from the right page that does not contain the
answer does not count)."""
import json, re, sys, time
from rag.ingest import load_chunks
from rag.retrievers import Retriever
from rag.metrics import hit_at_k, reciprocal_rank, ndcg_at_k

K = 5

def relevant(chunk, g):
    return chunk["doc"] == g["doc"] and re.search(g["pattern"], chunk["text"], re.I) is not None

def evaluate(retriever, golden, strategies=Retriever.STRATEGIES, k=K):
    rows, misses = {}, {}
    n_rel = lambda g: sum(relevant(c, g) for c in retriever.chunks)
    for s in strategies:
        m = {"hit@1": 0, "hit@3": 0, f"hit@{k}": 0, "mrr": 0, f"ndcg@{k}": 0}; t0 = time.time(); misses[s] = []
        for g in golden:
            rels = [int(relevant(c, g)) for c in retriever.search(g["q"], k, s)]
            m["hit@1"] += hit_at_k(rels, 1); m["hit@3"] += hit_at_k(rels, 3); m[f"hit@{k}"] += hit_at_k(rels, k)
            m["mrr"] += reciprocal_rank(rels); m[f"ndcg@{k}"] += ndcg_at_k(rels, k, max(1, n_rel(g)))
            if not any(rels): misses[s].append(g["q"])
        rows[s] = {a: round(b / len(golden), 3) for a, b in m.items()}
        rows[s]["ms/query"] = round((time.time() - t0) * 1000 / len(golden))
    return rows, misses

def table(rows):
    cols = list(next(iter(rows.values())).keys())
    out = ["| strategy | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for s, r in rows.items(): out.append(f"| {s} | " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)

if __name__ == "__main__":
    golden = json.load(open("data/golden.json"))
    report = []
    for clean in (False, True):
        chunks = load_chunks(clean=clean)
        rows, misses = evaluate(Retriever(chunks), golden)
        title = f"Boilerplate removed: {clean}  ({len(chunks)} chunks, {len(golden)} questions)"
        print("\n" + title); print(table(rows))
        report.append(f"### {title}\n\n{table(rows)}\n")
        for s in ("bm25", "dense", "hybrid", "hybrid+rerank"):
            if misses[s] and clean: report.append(f"Misses for `{s}`: " + "; ".join(misses[s]) + "\n")
    open("results.md", "w").write("# Retrieval evaluation\n\n" + "\n".join(report))
    print("\nwrote results.md")
