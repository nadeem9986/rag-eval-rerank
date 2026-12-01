"""Four retrieval strategies over the same chunks: bm25, dense, hybrid (RRF), hybrid + cross-encoder rerank.
All models are free and run on CPU through ONNX (fastembed), no API key."""
import hashlib, json, os, re
import numpy as np
from rank_bm25 import BM25Okapi
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
_tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())

class Retriever:
    def __init__(self, chunks, embed_model=EMBED_MODEL, rerank_model=RERANK_MODEL):
        self.chunks = chunks
        self.bm25 = BM25Okapi([_tok(c["text"]) for c in chunks])
        self.embedder = TextEmbedding(embed_model)
        self.emb = np.array(list(self.embedder.embed([c["text"] for c in chunks], batch_size=8)))
        self.emb /= np.linalg.norm(self.emb, axis=1, keepdims=True)
        self._reranker = None; self.rerank_model = rerank_model

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = TextCrossEncoder(self.rerank_model)
        return self._reranker

    def _rerank_scores(self, q, cand):
        """Cross-encoder scores, cached on disk (data/cache/rerank.json, git-ignored) so reruns of the evaluation are fast."""
        path = "data/cache/rerank.json"
        if not hasattr(self, "_rc"):
            self._rc = json.load(open(path)) if os.path.exists(path) else {}
        key = lambda i: hashlib.sha1((q + "\x00" + self.chunks[i]["text"]).encode()).hexdigest()
        todo = [i for i in cand if key(i) not in self._rc]
        if todo:
            new = list(self.reranker.rerank(q, [self.chunks[i]["text"] for i in todo], batch_size=4))
            for i, s in zip(todo, new): self._rc[key(i)] = float(s)
            os.makedirs("data/cache", exist_ok=True); json.dump(self._rc, open(path, "w"))
        return [self._rc[key(i)] for i in cand]

    def bm25_rank(self, q, k):
        s = self.bm25.get_scores(_tok(q)); return list(np.argsort(-s)[:k])

    def dense_rank(self, q, k):
        v = np.array(list(self.embedder.query_embed([q])))[0]; v /= np.linalg.norm(v)
        return list(np.argsort(-(self.emb @ v))[:k])

    def hybrid_rank(self, q, k, pool=30, rrf_k=60):
        """Reciprocal rank fusion: score = sum 1/(rrf_k + rank) over both lists."""
        score = {}
        for ranking in (self.bm25_rank(q, pool), self.dense_rank(q, pool)):
            for r, i in enumerate(ranking):
                score[int(i)] = score.get(int(i), 0) + 1 / (rrf_k + r + 1)
        return [i for i, _ in sorted(score.items(), key=lambda x: -x[1])[:k]]

    def rerank_rank(self, q, k, pool=20):
        cand = self.hybrid_rank(q, pool)
        scores = self._rerank_scores(q, cand)
        order = np.argsort(-np.array(scores))
        return [cand[j] for j in order[:k]]

    STRATEGIES = ("bm25", "dense", "hybrid", "hybrid+rerank")

    def search(self, q, k=5, strategy="hybrid+rerank"):
        fn = {"bm25": self.bm25_rank, "dense": self.dense_rank, "hybrid": self.hybrid_rank,
              "hybrid+rerank": self.rerank_rank}[strategy]
        return [self.chunks[int(i)] for i in fn(q, k)]
