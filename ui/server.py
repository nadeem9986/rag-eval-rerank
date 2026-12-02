"""Local UI for rag-eval-rerank. Run from the project folder:  python -m ui.server   then open http://127.0.0.1:8001
Streams every step (translate, four retrieval strategies with scores, answer, citation check) to the browser as it happens.
Uses only the standard library plus the project's own modules."""
import json, os, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from rag.ingest import load_chunks
from rag.retrievers import Retriever
from rag import answer as ans

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.getenv("PORT", "8001"))
LOCK = threading.Lock()          # the retriever and the rerank cache are not thread-safe
STATE = {}

PLAIN = {"bm25": "bm25 (matches exact words)", "dense": "dense (matches meaning)",
         "hybrid": "hybrid (words + meaning merged)", "hybrid+rerank": "hybrid+rerank (merged, then double-checked)"}

def snippet(t, n=220):
    t = re.sub(r"\s+", " ", t).strip()
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + "..."

def rows(R, ids, scores, label):
    return [{"rank": i + 1, "id": int(c), "doc": R.chunks[int(c)]["doc"], "url": R.chunks[int(c)]["url"],
             "score": round(float(s), 4), "score_label": label, "snippet": snippet(R.chunks[int(c)]["text"]),
             "text": R.chunks[int(c)]["text"]} for i, (c, s) in enumerate(zip(ids, scores))]

def run_strategy(R, q, name, k):
    """Same ranking code the project uses, plus the score behind each rank so you can see why."""
    t0 = time.time()
    if name == "bm25":
        s = R.bm25.get_scores(ans_tok(q)); ids = list(s.argsort()[::-1][:k]); sc = [s[i] for i in ids]; lab = "BM25"
    elif name == "dense":
        import numpy as np
        v = np.array(list(R.embedder.query_embed([q])))[0]; v /= np.linalg.norm(v)
        s = R.emb @ v; ids = list(np.argsort(-s)[:k]); sc = [s[i] for i in ids]; lab = "cosine"
    elif name == "hybrid":
        pool, rrf_k, score = 30, 60, {}
        for ranking in (R.bm25_rank(q, pool), R.dense_rank(q, pool)):
            for r, i in enumerate(ranking): score[int(i)] = score.get(int(i), 0) + 1 / (rrf_k + r + 1)
        top = sorted(score.items(), key=lambda x: -x[1])[:k]; ids = [i for i, _ in top]; sc = [x for _, x in top]; lab = "RRF"
    else:
        import numpy as np
        cand = R.hybrid_rank(q, 20); scores = R._rerank_scores(q, cand); order = np.argsort(-np.array(scores))[:k]
        ids = [cand[j] for j in order]; sc = [scores[j] for j in order]; lab = "cross-encoder"
    return {"strategy": name, "ms": round((time.time() - t0) * 1000), "rows": rows(R, ids, sc, lab)}

def ans_tok(s): return re.findall(r"[a-z0-9]+", s.lower())

def llm_info():
    p = os.getenv("LLM_PROVIDER", "pollinations")
    from rag.llm import PRESETS
    base, keyvar, model = PRESETS.get(p, ("", None, ""))
    return {"provider": p, "model": os.getenv("LLM_MODEL", model),
            "key_ok": (keyvar is None) or bool(os.getenv("LLM_API_KEY") or os.getenv(keyvar))}

def stream_ask(emit, q, k, use_llm, strategy):
    R = STATE["R"]
    emit("start", {"question": q, "k": k, "strategy": strategy, "llm": llm_info() if use_llm else None})
    q_en = q
    if use_llm:
        emit("step", {"id": "translate", "state": "running", "label": "Checking the language of the question"})
        t0 = time.time()
        q_en = ans.to_english(q)
        emit("step", {"id": "translate", "state": "done", "ms": round((time.time() - t0) * 1000),
                      "label": "Translated to English" if q_en != q else "Question is English, no translation needed", "detail": q_en})
    results = {}
    for name in Retriever.STRATEGIES:
        emit("step", {"id": name, "state": "running", "label": f"Searching with {PLAIN.get(name, name)}"})
        with LOCK: r = run_strategy(R, q_en, name, k)
        results[name] = r
        emit("step", {"id": name, "state": "done", "ms": r["ms"], "label": f"{PLAIN.get(name, name)}: top {len(r['rows'])} paragraphs"})
        emit("strategy", r)
    # which chunks each strategy found, side by side
    ids = []
    for name in Retriever.STRATEGIES:
        for row in results[name]["rows"]:
            if row["id"] not in ids: ids.append(row["id"])
    matrix = [{"id": i, "doc": R.chunks[i]["doc"], "snippet": snippet(R.chunks[i]["text"], 110),
               "ranks": {n: next((r["rank"] for r in results[n]["rows"] if r["id"] == i), None) for n in Retriever.STRATEGIES}} for i in ids]
    emit("matrix", {"rows": matrix})
    if not use_llm:
        emit("done", {"answered": False}); return
    hits = [R.chunks[r["id"]] for r in results[strategy]["rows"][:k]]
    emit("step", {"id": "answer", "state": "running", "label": f"Asking the model, using the top {len(hits)} paragraphs from {strategy}"})
    t0 = time.time()
    try:
        out = ans.answer(q_en, hits, original=q)
    except Exception as e:
        emit("step", {"id": "answer", "state": "error", "label": "The model call failed", "detail": str(e)[:300]})
        emit("done", {"answered": False}); return
    emit("step", {"id": "answer", "state": "done", "ms": round((time.time() - t0) * 1000), "label": "Answer written, citations checked"})
    emit("answer", {"text": out["answer"], "sources": out["sources"], "citations": out["citations"],
                    "idk": out["answer"].strip().lower().startswith("i don't have information")})
    emit("done", {"answered": True})

def stream_eval(emit):
    from rag.evaluate import relevant, K
    from rag.metrics import hit_at_k, reciprocal_rank, ndcg_at_k
    R = STATE["R"]; golden = json.load(open("data/golden.json"))
    emit("start", {"n": len(golden)})
    for s in Retriever.STRATEGIES:
        m = {"hit@1": 0, "hit@3": 0, "hit@5": 0, "mrr": 0, "ndcg@5": 0}; t0 = time.time(); misses = []
        emit("strategy_start", {"strategy": s})
        for qi, g in enumerate(golden, 1):
            with LOCK: found = R.search(g["q"], K, s)
            rels = [int(relevant(c, g)) for c in found]
            nrel = max(1, sum(relevant(c, g) for c in R.chunks))
            m["hit@1"] += hit_at_k(rels, 1); m["hit@3"] += hit_at_k(rels, 3); m["hit@5"] += hit_at_k(rels, 5)
            m["mrr"] += reciprocal_rank(rels); m["ndcg@5"] += ndcg_at_k(rels, K, nrel)
            if not any(rels): misses.append(g["q"])
            emit("progress", {"strategy": s, "i": qi, "n": len(golden), "q": g["q"], "hit": bool(rels and rels[0]), "found": bool(any(rels))})
        res = {a: round(b / len(golden), 3) for a, b in m.items()}; res["ms/query"] = round((time.time() - t0) * 1000 / len(golden))
        emit("strategy_done", {"strategy": s, "metrics": res, "misses": misses})
    emit("done", {})

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, body, ctype):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def _sse(self, fn, *args):
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache"); self.end_headers()
        def emit(ev, data):
            self.wfile.write(f"event: {ev}\ndata: {json.dumps(data)}\n\n".encode()); self.wfile.flush()
        try: fn(emit, *args)
        except (BrokenPipeError, ConnectionResetError): pass
        except Exception as e:
            try: emit("fatal", {"error": str(e)[:300]})
            except Exception: pass
    def do_GET(self):
        u = urlparse(self.path); qs = parse_qs(u.query); g = lambda k, d="": qs.get(k, [d])[0]
        if u.path == "/":
            return self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
        if u.path == "/api/info":
            R = STATE["R"]
            docs = sorted({c["doc"] for c in R.chunks})
            return self._send(200, json.dumps({"chunks": len(R.chunks), "docs": docs, "llm": llm_info(),
                              "strategies": list(Retriever.STRATEGIES), "golden": len(json.load(open("data/golden.json")))}).encode(), "application/json")
        if u.path == "/api/ask":
            q = g("q").strip()[:1000]
            if not q: return self._send(400, b'{"error":"empty question"}', "application/json")
            k = max(1, min(10, int(g("k", "4")))); strategy = g("strategy", "hybrid+rerank")
            if strategy not in Retriever.STRATEGIES: strategy = "hybrid+rerank"
            return self._sse(stream_ask, q, k, g("llm", "1") == "1", strategy)
        if u.path == "/api/eval":
            return self._sse(stream_eval)
        self._send(404, b"not found", "text/plain")

def main():
    if not os.path.exists("data/docs.json"):
        sys.exit("data/docs.json is missing. Run:  python scrape_corpus.py")
    print("Loading chunks and models (first run downloads about 130 MB)...", flush=True)
    STATE["R"] = Retriever(load_chunks())
    print(f"Ready: {len(STATE['R'].chunks)} chunks. Open http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()

if __name__ == "__main__":
    main()
