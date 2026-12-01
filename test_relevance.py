from rag.evaluate import relevant
def test_relevant_needs_doc_and_pattern():
    g = {"doc": "D", "pattern": "two years"}
    assert relevant({"doc": "D", "text": "within TWO YEARS"}, g)
    assert not relevant({"doc": "E", "text": "two years"}, g)
    assert not relevant({"doc": "D", "text": "nothing"}, g)
