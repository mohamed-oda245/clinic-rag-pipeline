# clinic-rag-pipeline

A small retrieval-augmented question answering pipeline in plain Python, with no dependencies, and an evaluation script that scores each stage separately: retrieve, answer, refuse. It builds on the ideas in [rag-retrieval-baseline](https://github.com/mohamed-oda245/rag-retrieval-baseline) (BM25 plus recall@k and MRR) and adds a second retriever, fusion, answer generation with citations, and refusal.

> **Synthetic and tiny.** 24 passages from an invented clinic ("Nile Dental") and 34 questions (28 answerable, 6 not in the passages), all written for this repo. No LLM is used or called. The default answerer is extractive: it copies sentences from the retrieved passages. Numbers below describe this toy set only, and with so few questions one miss moves a score by 3 to 7 points.

## What is in it

- \`BM25\`, \`TfidfCosine\`, and \`Hybrid\` (reciprocal rank fusion of the two).
- \`ExtractiveAnswerer\`: picks the sentence or two that best match the question and cites the passage ids. It cannot invent text.
- Refusal: if the best retrieval score is below a threshold, or nothing matches, it returns no answer instead of guessing.
- \`CallableGenerator\`: a hook to plug in any function (for example an LLM call). Not used in the results, and tested only with a fake function.
- \`evaluate.py\`: recall@1, recall@3, MRR, whether the answer contains the gold phrase, whether it cites only the gold passage, and refusal behaviour on unanswerable questions.

## Results

Retrieval over the 28 answerable questions (nothing is tuned here):

| Retriever | recall@1 | recall@3 | MRR |
|---|---|---|---|
| BM25 | 0.893 | 0.964 | 0.929 |
| TF-IDF cosine | 0.857 | 0.964 | 0.911 |
| Hybrid (RRF) | 0.893 | 0.964 | 0.929 |

End to end, hybrid retriever, extractive answerer. The even-indexed questions (17) were used to pick the refusal threshold (BM25 score 2.0). The other 17 are only scored:

- Answer contains the gold phrase: 13 of 14 answerable.
- Cites only the gold passage: 9 of 14. In 5 cases an extra, less relevant sentence from another passage was added.
- Wrongly refused: 0 of 14.
- Correctly refused unanswerable questions: 1 of 3.

Plain reading: retrieval on this toy set is good, hybrid fusion did not beat BM25 here, and **refusal is weak**. Two of three questions that the passages cannot answer ("What is the price of a hair transplant?", "Do you have a branch in Alexandria?") still got an answer, because they share a few words with unrelated passages ("price", "branch"). A lexical score threshold cannot tell "shares a word" from "answers the question". Fixing that needs a model that judges answerability. This repo does not claim to solve it.

One retrieval failure is kept in the data on purpose: "Can I pay in parts for a big treatment?" misses the installments passage because the words do not overlap ("parts" versus "installments"). Lexical retrievers cannot bridge that without a dense or learned retriever.

## Run it

\`\`\`bash
python -m unittest discover -s tests # 16 tests
cd src && python -m ragpipe # the tables above
cd src && python -m ragpipe -v # every test question with its answer and citations
\`\`\`

Python 3.9 or newer. Nothing to install.

## Tests

16 tests: data checks (every gold answer phrase really appears in its gold passage), tokenizer and sentence splitting, each retriever finds an obvious passage, determinism, retrieval quality floors (recall@3 at least 0.9, MRR at least 0.85), every answer sentence is copied verbatim from a cited passage, refusal on a nonsense query, the pluggable generator, a disjoint dev/test split, and an end-to-end floor on the held-out half. The floors are regression guards on this small set, not claims about real-world quality.

16 tests now, and the tables at the top are one of them: `tests/test_claims.py` recomputes every cell from the committed data (recall@1, recall@3 and MRR for each retriever, and the four end-to-end counts on the test half) and fails if any of them moves. The README cannot quote an older run, and the workflow runs it on every push.

## Limits

- Tiny, invented data, English only. No real documents, no real users.
- The suffix stripper is crude ("braces" becomes "brac"), which is enough here but not a real stemmer.
- The "answer contains the gold phrase" check is lenient: it counts an answer that includes the right sentence even when extra text is attached. The separate citation column shows how often that happens.
- Threshold tuning used 17 questions. Treat the end-to-end numbers as an illustration of the method.

## Next steps worth doing

A dense retriever, an answerability classifier for refusal, a larger and externally written question set, and an LLM generator compared against the extractive one on the same questions.
