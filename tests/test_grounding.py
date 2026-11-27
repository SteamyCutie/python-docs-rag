import json
import unittest

from rag.answer import UNKNOWN, generate
from rag.chunks import chunks, windows
from eval.run import GOLD, relevant


class GroundingTests(unittest.TestCase):
    def setUp(self):
        self.hit = {"id": "zipfile.ZipFile.testzip#0", "heading": "zipfile.ZipFile.testzip",
                    "text": "Read all the files and check the CRC. Return None on success.", "url": "docs"}

    def test_citations_are_copied_from_retrieved_evidence(self):
        out = generate("How?", [self.hit], lambda *_: {"passage": 1}, lambda *_: True)
        self.assertEqual(out["citations"][0]["chunk"], self.hit["id"])
        self.assertEqual(out["citations"][0]["text"], self.hit["text"])

    def test_insufficient_passage_abstains(self):
        result = generate("What is the CRC of my file?", [self.hit],
                          lambda *_: {"passage": 1}, lambda *_: False)
        self.assertEqual(result, {"answer": UNKNOWN, "citations": []})

    def test_invalid_model_references_abstain(self):
        for value in (0, 100, True, "1", None, [1]):
            self.assertEqual(generate("How?", [self.hit], lambda *_: {"passage": value})["answer"], UNKNOWN)

    def test_chunkers_cover_gold_evidence(self):
        cases = [json.loads(line) for line in GOLD.read_text().splitlines()]
        for strategy in ("fixed", "section"):
            docs = [{"heading": r[1], "text": r[3]} for r in chunks(strategy)]
            for case in cases:
                if case["heading"]:
                    self.assertTrue(any(relevant(case, doc) for doc in docs), case["id"])

    def test_fixed_overlap(self):
        self.assertEqual(list(windows("a b c d e".split(), 3, 1)), ["a b c", "c d e"])
