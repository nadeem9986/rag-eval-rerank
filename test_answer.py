from rag.answer import answer, check_citations, build_messages
CH = [{"doc": "A", "url": "u1", "text": "x"}, {"doc": "B", "url": "u2", "text": "y"}]
def test_invalid_citation_flagged(): assert check_citations("yes [1] [5]", 2) == {"cited": [1, 5], "invalid": [5]}
def test_prompt_numbers_chunks(): assert "[2] (B)" in build_messages("q", CH)[1]["content"]
def test_answer_with_fake_llm():
    out = answer("q", CH, llm=lambda m: "It is X [1].")
    assert out["citations"]["invalid"] == [] and out["sources"][0]["url"] == "u1"
