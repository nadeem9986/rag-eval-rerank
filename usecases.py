"""End-to-end check with a real LLM: answerable and unanswerable questions. Run: python usecases.py
Pass rules: answerable -> answer contains an expected phrase AND cites a chunk from the expected document, no invalid citations.
            unanswerable -> answer says it has no information (and does not invent one)."""
import json, re, sys
from rag.ingest import load_chunks
from rag.retrievers import Retriever
from rag.answer import answer

CASES = [
 ("Can a gift deed for a minor son be accepted by his father?", "Gift Deed", r"guardian"),
 ("What is the time limit to file a consumer complaint?", "Consumer Complaint", r"two years|2 years"),
 ("Does a will have to be registered?", "Will In Favour Of Family", r"not mandatory|no"),
 ("What is a sleeping partner?", "Partnership Agreement", r"not actively|does not actively|profit"),
 ("Is a power of attorney cancelled when the grantor dies?", "General Power Of Attorney", r"revoked|cancel|ceases"),
 ("Do I need stamp paper for an NDA if I am an individual?", "Non Disclosure Confidentiality Agreement", r"stamp paper"),
 ("Are loans between family members taxable in India?", "Loan Agreement", r"not taxable|no tax|are not"),
 ("What is the capital gains tax rate on selling shares in India?", None, None),
 ("How do I apply for a US tourist visa?", None, None),
 ("What is the weather in Bengaluru today?", None, None),
]
NOINFO = re.compile(r"don.t have information|do not have information|no information|not (?:covered|mentioned|provided|contain)", re.I)

def main():
    r = Retriever(load_chunks()); res = []
    for q, doc, pat in CASES:
        hits = r.search(q, 4, "hybrid+rerank"); out = answer(q, hits)
        a = out["answer"]; cited = [hits[n - 1]["doc"] for n in out["citations"]["cited"] if 1 <= n <= len(hits)]
        if doc:
            ok = bool(re.search(pat, a, re.I)) and doc in cited and not out["citations"]["invalid"]
        else:
            ok = bool(NOINFO.search(a)) and not cited
        res.append({"q": q, "expected": doc or "NO ANSWER", "pass": ok, "answer": a, "cited_docs": cited, "top_doc": hits[0]["doc"]})
        print(("PASS " if ok else "FAIL ") + q, "->", a[:160].replace("\n", " "), flush=True)
    json.dump(res, open("usecases_results.json", "w"), indent=1)
    print(f"\n{sum(x['pass'] for x in res)}/{len(res)} passed")

if __name__ == "__main__":
    main()
