# RAG Document Q&A

Retrieval-augmented question answering over a folder of text documents, built
from scratch in pure Python (standard library only — no packages to install,
no API keys).

## What it does

Ask a question; the system retrieves the most relevant passages from the
documents and composes an answer **only** from sentences in those passages,
each followed by a citation like `[data_retention:chunk-0]` so every claim
can be traced to its source. If nothing relevant is found, it says so
instead of guessing.

```bash
python3 rag_qa.py "How long are customer account records retained after closure?"
# Customer account records are retained for six years after account closure
# to meet financial regulation requirements, then securely deleted.
# [data_retention:chunk-0] Employee payroll records are retained for seven
# years. [data_retention:chunk-0]

python3 rag_qa.py "What is the mileage rate?" --show-sources   # see retrieved passages + scores
python3 rag_qa.py "Your question" --corpus path/to/your/docs   # your own .txt files
```

## Architecture

```
.txt documents
  -> chunking        overlapping 60-word windows (15-word overlap)
  -> TF-IDF index    sublinear TF, smoothed IDF, L2-normalised vectors
  -> retrieval       cosine similarity (dot product of normalised vectors)
  -> answer          extractive: best-matching sentences + citations
```

- **Chunking** (`chunk_text`): overlapping windows keep sentences that
  straddle a boundary retrievable from both sides.
- **TF-IDF from scratch** (`TfidfIndex`): no scikit-learn. Stopword removal,
  `1 + log(tf)` term weighting, smoothed IDF, sparse dict vectors.
- **Extractive generation** (`extractive_answer`): sentences are scored by
  chunk relevance plus query-term overlap; the top sentences are returned
  verbatim with citations. Deliberately not generative — it cannot hallucinate
  facts, at the cost of fluency and multi-hop reasoning.

## Evaluation

`evaluate.py` runs 15 hand-labelled questions (each with its relevant
document) against the bundled 5-document sample corpus (16 chunks) and
reports retrieval quality:

```bash
python3 evaluate.py
# recall@1: 1.000
# recall@3: 1.000
# recall@5: 1.000
# mrr: 1.000
# questions: 15
# chunks_indexed: 16
```

Honest caveat: the sample corpus is tiny and topically distinct, so perfect
scores are expected — this validates the pipeline end to end, it does not
prove performance on a large, messy corpus. A harder evaluation would use
hundreds of documents, near-duplicate topics, and paraphrased questions with
little word overlap.

## Tests

```bash
python3 -m unittest discover -s tests -v   # 8 tests: chunking, retrieval, citations, corpus
```

## Limitations

- Keyword retrieval only: paraphrases with no shared vocabulary are missed
  (e.g. "sacked" vs "dismissed"). Dense embeddings would fix this.
- Extractive answers can read disjointedly and cannot synthesise across
  documents or do arithmetic.
- Word-window chunking ignores document structure (headings, tables, PDFs).
- In-memory index; no persistence or incremental updates.

## What I'd improve next

1. Swap TF-IDF for sentence embeddings (e.g. a small transformer) and compare
   Recall@k / MRR on the same labelled set, including paraphrased questions.
2. Add a generative step that rewrites retrieved passages into a fluent
   answer constrained to the citations, with a faithfulness check.
3. Structure-aware chunking (headings/sections) and PDF/HTML loaders.
4. Persist the index and support incremental document updates.

## Requirements

Python 3.10+. Standard library only — see `requirements.txt`.

## Licence

MIT — see `LICENSE`.
