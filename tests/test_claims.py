"""The metrics table in the README, checked as printed.

The README prints a table of recall@1, recall@3 and MRR for three retrievers,
and four end-to-end counts on the test half. The suite asserted floors
(recall@3 at least 0.9, MRR at least 0.85), which is weaker than the table:
the numbers could drift while the floors still passed, and the README would go
on quoting an older run.

This pins every cell to the committed data. Nothing here is random, so the
numbers are stable; if a retriever changes, this fails and the README has to be
updated with the new table rather than going quietly stale.

Run from the repository root:  python -m unittest discover -s tests
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ragpipe.evaluate import answer_metrics, retrieval_metrics, split_dev_test, tune_threshold  # noqa: E402
from ragpipe.pipeline import (BM25, ExtractiveAnswerer, Hybrid, RagPipeline,  # noqa: E402
                              TfidfCosine, load_passages, load_questions)

PASSAGES = load_passages("data/passages.jsonl")
QUESTIONS = load_questions("data/questions.jsonl")

# The table in the README, row for row.
README_TABLE = {
    "bm25": {"recall@1": 0.929, "recall@3": 0.964, "mrr": 0.946},
    "tfidf": {"recall@1": 0.893, "recall@3": 0.964, "mrr": 0.929},
    "hybrid": {"recall@1": 0.929, "recall@3": 0.964, "mrr": 0.946},
}


class TestReadmeTable(unittest.TestCase):
    def test_retrieval_table(self):
        for name, cls in (("bm25", BM25), ("tfidf", TfidfCosine), ("hybrid", Hybrid)):
            m = retrieval_metrics(cls(PASSAGES), QUESTIONS)
            for key, want in README_TABLE[name].items():
                self.assertAlmostEqual(m[key], want, places=3, msg=f"{name} {key}")

    def test_answerable_question_count(self):
        # "over 28 answerable questions"
        self.assertEqual(retrieval_metrics(BM25(PASSAGES), QUESTIONS)["n"], 28)

    def test_end_to_end_counts_on_the_test_half(self):
        dev, test = split_dev_test(QUESTIONS)
        threshold = tune_threshold(
            lambda t: RagPipeline(Hybrid(PASSAGES), ExtractiveAnswerer(Hybrid(PASSAGES).bm.idf), min_score=t),
            dev,
        )
        pipe = RagPipeline(Hybrid(PASSAGES), ExtractiveAnswerer(Hybrid(PASSAGES).bm.idf), min_score=threshold)
        m = answer_metrics(pipe, test)

        # "13 of 14 answers contain the gold phrase, 9 of 14 cite only the gold
        # passage, 0 wrong refusals, 1 of 3 correct refusals"
        self.assertEqual(m["answerable"], 14)
        self.assertEqual(m["answer_contains_gold"], 13)
        self.assertEqual(m["cites_only_gold_passage"], 9)
        self.assertEqual(m["wrongly_refused"], 0)
        self.assertEqual(m["unanswerable"], 3)
        self.assertEqual(m["correctly_refused"], 1)


if __name__ == "__main__":
    unittest.main()
