import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ragpipe import (BM25, TfidfCosine, Hybrid, ExtractiveAnswerer, CallableGenerator, RagPipeline,  # noqa: E402
                     load_passages, load_questions, tokenize, split_sentences)
from ragpipe.evaluate import retrieval_metrics, answer_metrics, split_dev_test, tune_threshold  # noqa: E402

D = os.path.join(os.path.dirname(__file__), "..", "data")
PASSAGES = load_passages(os.path.join(D, "passages.jsonl"))
QS = load_questions(os.path.join(D, "questions.jsonl"))
BY_ID = {p.id: p for p in PASSAGES}


class TestData(unittest.TestCase):
    def test_gold_passages_exist_and_contain_gold_answer(self):
        for q in QS:
            if q["answerable"]:
                self.assertIn(q["gold_passage"], BY_ID)
                self.assertIn(q["gold_answer"].lower(), BY_ID[q["gold_passage"]].text.lower(), q["question"])

    def test_unanswerable_have_no_gold(self):
        for q in QS:
            if not q["answerable"]:
                self.assertIsNone(q["gold_passage"])


class TestText(unittest.TestCase):
    def test_tokenize_drops_stopwords_and_stems_crudely(self):
        # the suffix stripper is crude: "braces" and "brace" end up as different tokens
        self.assertEqual(tokenize("The braces are lasting"), ["brac", "last"])
        self.assertEqual(tokenize("brace"), ["brace"])

    def test_split_sentences(self):
        self.assertEqual(len(split_sentences("One. Two! Three?")), 3)


class TestRetrieval(unittest.TestCase):
    def test_bm25_finds_obvious_passage(self):
        self.assertEqual(BM25(PASSAGES).search("panoramic xray cost", 1)[0][0].id, "p10")

    def test_tfidf_and_hybrid_find_obvious_passage(self):
        self.assertEqual(TfidfCosine(PASSAGES).search("autoclave sterilize instruments", 1)[0][0].id, "p12")
        self.assertEqual(Hybrid(PASSAGES).search("autoclave sterilize instruments", 1)[0][0].id, "p12")

    def test_search_is_deterministic(self):
        r = Hybrid(PASSAGES)
        self.assertEqual(r.search("opening hours friday"), r.search("opening hours friday"))

    def test_quality_floor(self):
        for r in (BM25(PASSAGES), TfidfCosine(PASSAGES), Hybrid(PASSAGES)):
            m = retrieval_metrics(r, QS)
            self.assertGreaterEqual(m["recall@3"], 0.9)
            self.assertGreaterEqual(m["mrr"], 0.85)


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.ret = Hybrid(PASSAGES)
        self.ans = ExtractiveAnswerer(self.ret.bm.idf)

    def test_answers_are_copied_from_cited_passages(self):
        pipe = RagPipeline(self.ret, self.ans, min_score=2.0)
        for q in QS:
            out = pipe.ask(q["question"])
            if out["answer"]:
                cited = " ".join(BY_ID[c].text for c in out["citations"])
                for s in split_sentences(out["answer"]):
                    self.assertIn(s, cited)

    def test_refuses_when_nothing_matches(self):
        pipe = RagPipeline(self.ret, self.ans, min_score=2.0)
        out = pipe.ask("zxqv wlpk")
        self.assertTrue(out["refused"])
        self.assertIsNone(out["answer"])

    def test_callable_generator_plugs_in(self):
        gen = CallableGenerator(lambda q, ps: f"fake answer from {len(ps)} passages")
        out = RagPipeline(self.ret, gen, k=2).ask("how much is whitening")
        self.assertEqual(out["answer"], "fake answer from 2 passages")
        self.assertEqual(len(out["citations"]), 2)

    def test_split_is_disjoint_and_complete(self):
        dev, test = split_dev_test(QS)
        self.assertEqual(len(dev) + len(test), len(QS))
        self.assertFalse({q["question"] for q in dev} & {q["question"] for q in test})

    def test_end_to_end_floor_on_held_out_half(self):
        dev, test = split_dev_test(QS)
        th = tune_threshold(lambda t: RagPipeline(self.ret, self.ans, min_score=t), dev)
        m = answer_metrics(RagPipeline(self.ret, self.ans, min_score=th), test)
        self.assertGreaterEqual(m["answer_contains_gold"] / m["answerable"], 0.75)


if __name__ == "__main__":
    unittest.main()
