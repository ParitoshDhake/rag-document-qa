"""Evaluate retrieval quality on a labelled question set.

Reports Recall@k (is a relevant document in the top k retrieved chunks?)
and MRR (mean reciprocal rank of the first relevant chunk). Relevance is
labelled at document level in questions.json.
"""

from __future__ import annotations

import json
from pathlib import Path

from rag_qa import TfidfIndex, load_corpus

HERE = Path(__file__).parent


def evaluate(top_ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, float]:
    """Run the labelled questions through the index and return metrics."""
    index = TfidfIndex(load_corpus(HERE / "sample_corpus"))
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    max_k = max(top_ks)
    hits = {k: 0 for k in top_ks}
    reciprocal_ranks = []
    for item in questions:
        relevant = set(item["relevant_docs"])
        retrieved = [chunk.doc_id for chunk, _ in index.search(item["question"], top_k=max_k)]
        first_rank = next((i + 1 for i, doc in enumerate(retrieved) if doc in relevant), None)
        reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)
        for k in top_ks:
            if first_rank is not None and first_rank <= k:
                hits[k] += 1
    n = len(questions)
    metrics = {f"recall@{k}": hits[k] / n for k in top_ks}
    metrics["mrr"] = sum(reciprocal_ranks) / n
    metrics["questions"] = n
    metrics["chunks_indexed"] = len(index.chunks)
    return metrics


if __name__ == "__main__":
    for name, value in evaluate().items():
        print(f"{name}: {value:.3f}" if isinstance(value, float) else f"{name}: {value}")
