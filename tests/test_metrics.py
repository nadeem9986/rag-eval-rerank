from rag.metrics import hit_at_k, reciprocal_rank, ndcg_at_k
def test_hit(): assert hit_at_k([0, 0, 1], 3) == 1 and hit_at_k([0, 0, 1], 2) == 0
def test_mrr(): assert reciprocal_rank([0, 1, 1]) == 0.5 and reciprocal_rank([0, 0]) == 0
def test_ndcg_perfect(): assert abs(ndcg_at_k([1, 1, 0], 3, 2) - 1) < 1e-9
def test_ndcg_worse(): assert ndcg_at_k([0, 0, 1], 3, 1) < 1
