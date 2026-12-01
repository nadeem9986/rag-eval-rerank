import math

def hit_at_k(rels, k): return float(any(rels[:k]))
def reciprocal_rank(rels):
    for i, r in enumerate(rels):
        if r: return 1 / (i + 1)
    return 0.0
def ndcg_at_k(rels, k, total_relevant):
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(total_relevant, k)))
    return dcg / ideal if ideal else 0.0
