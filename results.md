# Retrieval evaluation

### Boilerplate removed: False  (165 chunks, 31 questions)

| strategy | hit@1 | hit@3 | hit@5 | mrr | ndcg@5 | ms/query |
|---|---|---|---|---|---|---|
| bm25 | 0.677 | 0.774 | 0.806 | 0.734 | 0.699 | 1 |
| dense | 0.806 | 0.839 | 0.871 | 0.824 | 0.798 | 11 |
| hybrid | 0.806 | 0.839 | 0.871 | 0.829 | 0.779 | 12 |
| hybrid+rerank | 0.806 | 0.903 | 0.903 | 0.849 | 0.839 | 1165 |

### Boilerplate removed: True  (137 chunks, 31 questions)

| strategy | hit@1 | hit@3 | hit@5 | mrr | ndcg@5 | ms/query |
|---|---|---|---|---|---|---|
| bm25 | 0.613 | 0.806 | 0.806 | 0.704 | 0.689 | 0 |
| dense | 0.839 | 0.871 | 0.871 | 0.855 | 0.806 | 11 |
| hybrid | 0.774 | 0.839 | 0.839 | 0.801 | 0.749 | 11 |
| hybrid+rerank | 0.806 | 0.903 | 0.903 | 0.849 | 0.835 | 1151 |

Misses for `bm25`: Can a general power of attorney be used to sell immovable property?; Can I cancel a power of attorney I already gave?; Who can make a will and how old must they be?; How long do I have to file a consumer complaint?; Which documents are needed to register a marriage?; Where do I find stamp duty and article code for a rent agreement?

Misses for `dense`: Can a general power of attorney be used to sell immovable property?; Can I cancel a power of attorney I already gave?; Can I will ancestral property?; Where do I find stamp duty and article code for a rent agreement?

Misses for `hybrid`: Can a general power of attorney be used to sell immovable property?; Can I cancel a power of attorney I already gave?; Can I will ancestral property?; How long do I have to file a consumer complaint?; Where do I find stamp duty and article code for a rent agreement?

Misses for `hybrid+rerank`: Can a general power of attorney be used to sell immovable property?; Can I cancel a power of attorney I already gave?; Where do I find stamp duty and article code for a rent agreement?
