"""Tests for the RAG pipeline. Run: python3 -m unittest discover -s tests"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag_qa import Chunk, TfidfIndex, answer_question, chunk_text, load_corpus, tokenize


class TestChunking(unittest.TestCase):
    def test_overlap_and_coverage(self):
        chunks = chunk_text("doc", " ".join(f"w{i}" for i in range(100)), chunk_size=60, overlap=15)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertIn("w0", chunks[0].text)
        self.assertIn("w99", chunks[-1].text)

    def test_empty_document(self):
        self.assertEqual(chunk_text("doc", "   "), [])

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_text("doc", "text", chunk_size=10, overlap=10)


class TestRetrieval(unittest.TestCase):
    def setUp(self):
        self.index = TfidfIndex([
            Chunk("cats", 0, "Cats sleep for long hours and groom themselves carefully."),
            Chunk("dogs", 0, "Dogs need daily walks, training and plenty of exercise."),
            Chunk("finance", 0, "Invoices must be paid within thirty days of receipt."),
        ])

    def test_tokenize_removes_stopwords(self):
        self.assertEqual(tokenize("What is the cat?"), ["cat"])

    def test_relevant_chunk_ranks_first(self):
        results = self.index.search("how much exercise do dogs need", top_k=2)
        self.assertEqual(results[0][0].doc_id, "dogs")
        self.assertGreater(results[0][1], 0.0)

    def test_unknown_query_returns_nothing(self):
        self.assertEqual(self.index.search("quantum chromodynamics lattice"), [])

    def test_answer_contains_citation(self):
        answer = answer_question(self.index, "when must invoices be paid")
        self.assertIn("[finance:chunk-0]", answer)


class TestSampleCorpus(unittest.TestCase):
    def test_corpus_loads_and_answers(self):
        index = TfidfIndex(load_corpus(Path(__file__).parent.parent / "sample_corpus"))
        self.assertGreater(len(index.chunks), 5)
        results = index.search("how long are customer records retained", top_k=1)
        self.assertEqual(results[0][0].doc_id, "data_retention")


if __name__ == "__main__":
    unittest.main()
