# Clinic Document Answerer

[![tests](https://github.com/mohamed-oda245/clinic-rag-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/mohamed-oda245/clinic-rag-pipeline/actions/workflows/tests.yml)

A question about a clinic's own policies goes in, and the passage the answer came from comes back with it. When the documents do not say, it says so instead of guessing.

It builds on the ideas in [rag-retrieval-baseline](https://github.com/mohamed-oda245/rag-retrieval-baseline) (BM25 plus recall@k and MRR) and adds a second retriever, fusion, answers with citations, and refusal.

1. **Answers With the Passage** → every answer names the passage it was copied from, and the answerer can only copy sentences, so it cannot invent one.
2. **Two Retrievers, Fused** → keyword and vector scoring rank separately and are then fused, so a question worded unlike the document still finds it.
3. **Refuses Out of Scope** → a score threshold picked on a dev split, so a question the documents do not cover gets a refusal rather than the nearest paragraph.
4. **Scored Stage by Stage** → retrieve, answer and refuse are measured separately, so a miss shows which stage missed.

## What the tests show

- **13 tests** with `python -m unittest discover -s tests`, including floors on recall@3 and MRR and a check that every answer sentence is copied verbatim from a cited passage.
- **Hybrid retrieval: recall@1 0.929, recall@3 0.964, MRR 0.946** over 28 answerable questions. End to end on the test half: 13 of 14 answers contain the gold phrase, 9 of 14 cite only the gold passage, 0 wrong refusals, 1 of 3 correct refusals.
- **The limits:** 24 invented passages, 34 invented questions, English only, and refusal is the weakest of the three stages.

> **Synthetic and tiny.** 24 passages from an invented clinic and 34 questions (28 answerable, 6 not in the passages), all written for this repo. No LLM is used or called. The default answerer is extractive: it copies sentences from the retrieved passages. Numbers below describe this toy set only, and with so few questions one miss moves a score by 3 to 7 points.

## What is in it

- `BM25`, `TfidfCosine`, and `Hybrid` (reciprocal rank fusion of the two).
- `ExtractiveAnswerer`: picks the sentence or two that best match the question and cites the passage ids. It cannot invent text.
- Refusal: if the best retrieval score is below a threshold, or nothing matches, it returns no answer instead of guessing.
- `CallableGenerator`: a hook to plug in any function (for example an LLM call). Not used in the results, and tested only with a fake function.
- `evaluate.py`: recall@1, recall@3, MRR, whether the answer contains the gold phrase, whether it cites only the gold passage, and refusal behaviour on unanswerable questions.

## Results

Retrieval over the 28 answerable questions (nothing is tuned here):

| Retriever | recall@1 | recall@3 | MRR |
|---|---|---|---|
| BM25 | 0.929 | 0.964 | 0.946 |
| TF-IDF cosine | 0.893 | 0.964 | 0.929 |
| Hybrid (RRF) | 0.929 | 0.964 | 0.946 |

End to end, hybrid retriever, extractive answerer. The even-indexed questions (17) were used to pick the refusal threshold (BM25 score 2.0). The other 17 are only scored:

- Answer contains the gold phrase: 13 of 14 answerable.
- Cites only the gold passage: 9 of 14. In 5 cases an extra, less relevant sentence from another passage was added.
- Wrongly refused: 0 of 14.
- Correctly refused unanswerable questions: 1 of 3.

Plain reading: retrieval on this toy set is good, hybrid fusion did not beat BM25 here, and **refusal is weak**. Two of three questions that the passages cannot answer ("What is the price of a hair transplant?", "Do you have a branch in Alexandria?") still got an answer, because they share a few words with unrelated passages ("price", "branch"). A lexical score threshold cannot tell "shares a word" from "answers the question". Fixing that needs a model that judges answerability. This repo does not claim to solve it.

One retrieval failure is kept in the data on purpose: "Can I pay in parts for a big treatment?" misses the installments passage because the words do not overlap ("parts" versus "installments"). Lexical retrievers cannot bridge that without a dense or learned retriever.

## Run it

```bash
python -m unittest discover -s tests      # 13 tests
cd src && python -m ragpipe               # the tables above
cd src && python -m ragpipe -v            # every test question with its answer and citations
```

Python 3.9 or newer. Nothing to install.

## Tests

13 tests: data checks (every gold answer phrase really appears in its gold passage), tokenizer and sentence splitting, each retriever finds an obvious passage, determinism, retrieval quality floors (recall@3 at least 0.9, MRR at least 0.85), every answer sentence is copied verbatim from a cited passage, refusal on a nonsense query, the pluggable generator, a disjoint dev/test split, and an end-to-end floor on the held-out half. The floors are regression guards on this small set, not claims about real-world quality.

## Limits

- Tiny, invented data, English only. No real documents, no real users.
- The suffix stripper is crude ("braces" becomes "brac"), which is enough here but not a real stemmer.
- The "answer contains the gold phrase" check is lenient: it counts an answer that includes the right sentence even when extra text is attached. The separate citation column shows how often that happens.
- Threshold tuning used 17 questions. Treat the end-to-end numbers as an illustration of the method.

## Next steps worth doing

A dense retriever, an answerability classifier for refusal, a larger and externally written question set, and an LLM generator compared against the extractive one on the same questions.
