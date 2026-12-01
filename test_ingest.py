from rag.ingest import clean_docs, chunk_doc
def mk(t, extra=""):
    return {"title": t, "url": "u/" + t, "content": "SHARED MENU PARAGRAPH that appears on every page of the site and is long enough.\n\n" + extra}
def test_boilerplate_removed():
    docs = clean_docs([mk("a", "Alpha unique paragraph about rental deposits and many other words here ok."),
                       mk("b", "Beta unique paragraph about gifts and many other words here okay fine."),
                       mk("c", "Gamma unique paragraph about wills and many other words here okay fine.")])
    assert all("SHARED MENU" not in p for d in docs for p in d["paragraphs"])
    assert len(docs[0]["paragraphs"]) == 1
def test_chunk_overlap():
    d = {"title": "t", "url": "u", "paragraphs": ["w " * 60, "x " * 60, "y " * 60]}
    ch = chunk_doc(d, max_words=100, overlap=1)
    assert len(ch) >= 2
    assert ch[0]["text"].split("\n\n")[-1] in ch[1]["text"]  # last paragraph repeats in the next chunk
