"""Load docs, drop site boilerplate, split into overlapping paragraph-packed chunks."""
import collections, json, re

def paragraphs(text):
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

def clean_docs(docs, min_docs=3, min_len=60):
    """Boilerplate = a paragraph that repeats in >= min_docs different pages (menus, banners, reviews).
    Also drops link-only/image-only lines and very short fragments."""
    freq = collections.Counter(p for d in docs for p in set(paragraphs(d["content"])))
    out = []
    for d in docs:
        keep = []
        for p in paragraphs(d["content"]):
            if freq[p] >= min_docs or len(p) < min_len or re.match(r"^\[[^\]]*\]\([^)]*\)$", p):
                continue
            keep.append(p)
        out.append({**d, "paragraphs": keep})
    return out

def chunk_doc(doc, max_words=110, overlap=1):
    """Pack consecutive paragraphs up to max_words; repeat the last `overlap` paragraph(s) in the next chunk."""
    chunks, cur, n = [], [], 0
    for p in doc["paragraphs"]:
        w = len(p.split())
        if cur and n + w > max_words:
            chunks.append(cur)
            cur = cur[-overlap:] if overlap else []
            n = sum(len(x.split()) for x in cur)
        cur.append(p); n += w
    if cur: chunks.append(cur)
    return [{"doc": doc["title"], "url": doc["url"], "text": "\n\n".join(c)} for c in chunks]

def load_chunks(path="data/docs.json", clean=True, **kw):
    docs = json.load(open(path, encoding="utf-8"))
    if clean:
        docs = clean_docs(docs)
    else:
        docs = [{**d, "paragraphs": paragraphs(d["content"])} for d in docs]
    chunks = []
    for d in docs:
        chunks += chunk_doc(d, **kw)
    for i, c in enumerate(chunks): c["id"] = i
    return chunks
