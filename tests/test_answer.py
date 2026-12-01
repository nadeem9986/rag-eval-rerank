from rag.answer import answer, check_citations, build_messages
CH = [{"doc": "A", "url": "u1", "text": "x"}, {"doc": "B", "url": "u2", "text": "y"}]
def test_invalid_citation_flagged(): assert check_citations("yes [1] [5]", 2) == {"cited": [1, 5], "invalid": [5]}
def test_prompt_numbers_chunks(): assert "[2] (B)" in build_messages("q", CH)[1]["content"]
def test_answer_with_fake_llm():
    out = answer("q", CH, llm=lambda m: "It is X [1].")
    assert out["citations"]["invalid"] == [] and out["sources"][0]["url"] == "u1"

from rag.answer import to_english, ask
def test_english_skips_llm(): assert to_english("Does a will have to be registered?", llm=lambda m: 1/0) == "Does a will have to be registered?"
def test_spanish_is_translated(): assert to_english("¿Hay que registrar un testamento?", llm=lambda m: "Must a will be registered?") == "Must a will be registered?"
def test_translate_failure_falls_back(): assert to_english("¿Qué es un socio?", llm=lambda m: 1/0) == "¿Qué es un socio?"
def test_ask_passes_original_language():
    class R:
        def search(self, q, k, s): assert q == "english q"; return CH
    seen = []
    def llm(m):
        seen.append(m[-1]["content"]); return "english q" if "Output only" in m[0]["content"] else "Sí [1]"
    out = ask("¿pregunta española qué?", R(), llm=llm)
    assert out["query_used"] == "english q" and "Translated from the original" in seen[-1]

from rag.answer import normalize_citations
def test_fullwidth_citations_normalized(): assert normalize_citations("ok【1†L1-L3】【2】.") == "ok[1][2]."
