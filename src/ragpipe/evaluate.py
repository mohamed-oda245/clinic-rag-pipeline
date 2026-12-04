import os
import sys
from .pipeline import (BM25, TfidfCosine, Hybrid, ExtractiveAnswerer, RagPipeline, load_passages, load_questions)

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def split_dev_test(qs):
    """Even-indexed questions tune the refusal threshold, odd-indexed are only scored. Deterministic."""
    return [q for i, q in enumerate(qs) if i % 2 == 0], [q for i, q in enumerate(qs) if i % 2 == 1]


def retrieval_metrics(retriever, qs, k=3):
    ans = [q for q in qs if q["answerable"]]
    r1 = r3 = rr = 0.0
    for q in ans:
        ids = [p.id for p, _ in retriever.search(q["question"], k)]
        if q["gold_passage"] in ids:
            r3 += 1
            rr += 1 / (ids.index(q["gold_passage"]) + 1)
        if ids and ids[0] == q["gold_passage"]:
            r1 += 1
    n = len(ans)
    return {"n": n, "recall@1": r1 / n, "recall@3": r3 / n, "mrr": rr / n}


def answer_metrics(pipe, qs):
    hit = n_ans = refused_ok = n_un = refused_wrong = clean = 0
    for q in qs:
        out = pipe.ask(q["question"])
        if q["answerable"]:
            n_ans += 1
            if out["answer"] and q["gold_answer"].lower() in out["answer"].lower():
                hit += 1
            if out["citations"] == [q["gold_passage"]]:
                clean += 1
            if out["refused"]:
                refused_wrong += 1
        else:
            n_un += 1
            if out["refused"]:
                refused_ok += 1
    return {"answerable": n_ans, "answer_contains_gold": hit, "cites_only_gold_passage": clean, "wrongly_refused": refused_wrong,
            "unanswerable": n_un, "correctly_refused": refused_ok}


def tune_threshold(make_pipe, dev):
    """Pick the BM25-score threshold that maximises (answers containing gold + correct refusals) on dev."""
    best = (-1, 0.0)
    for th in [x / 2 for x in range(0, 31)]:
        m = answer_metrics(make_pipe(th), dev)
        score = m["answer_contains_gold"] + m["correctly_refused"]
        if score > best[0]:
            best = (score, th)
    return best[1]


def build(passages, name):
    return {"bm25": BM25, "tfidf": TfidfCosine, "hybrid": Hybrid}[name](passages)


def main():
    passages = load_passages(os.path.join(ROOT, "data", "passages.jsonl"))
    qs = load_questions(os.path.join(ROOT, "data", "questions.jsonl"))
    dev, test = split_dev_test(qs)
    print(f"passages={len(passages)} questions={len(qs)} (dev {len(dev)}, test {len(test)}), all synthetic\n")
    print("Retrieval, all answerable questions (no tuning involved):")
    for name in ("bm25", "tfidf", "hybrid"):
        m = retrieval_metrics(build(passages, name), qs)
        print(f"  {name:7s} recall@1 {m['recall@1']:.3f}  recall@3 {m['recall@3']:.3f}  mrr {m['mrr']:.3f}   (n={m['n']})")
    print("\nEnd to end with the hybrid retriever and extractive answerer, refusal threshold tuned on dev:")
    ret = Hybrid(passages)
    ans = ExtractiveAnswerer(ret.bm.idf)
    th = tune_threshold(lambda t: RagPipeline(ret, ans, min_score=t), dev)
    m = answer_metrics(RagPipeline(ret, ans, min_score=th), test)
    print(f"  threshold {th}")
    print(f"  test: answers containing the gold phrase {m['answer_contains_gold']}/{m['answerable']}, citing only the gold passage {m['cites_only_gold_passage']}/{m['answerable']}, wrongly refused {m['wrongly_refused']}, "
          f"correct refusals {m['correctly_refused']}/{m['unanswerable']}")
    if "-v" in sys.argv:
        for q in test:
            o = RagPipeline(ret, ans, min_score=th).ask(q["question"])
            ok = (o["answer"] and q["gold_answer"] and q["gold_answer"].lower() in o["answer"].lower()) or (not q["answerable"] and o["refused"])
            print(("OK  " if ok else "MISS"), q["question"], "->", o["answer"], o["citations"])


if __name__ == "__main__":
    main()
