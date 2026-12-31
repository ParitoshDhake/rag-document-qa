"""Retrieval-augmented document Q&A, implemented with the standard library only.

Pipeline: load text documents -> split into overlapping chunks -> build a
TF-IDF index from scratch -> retrieve chunks by cosine similarity -> compose
an extractive answer from the best-matching sentences, with citations.

No external APIs and no third-party packages: ``python3 rag_qa.py "..."``
works on a clean clone.
"""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "on", "for", "and", "or", "with", "at", "by", "from",
    "what", "which", "who", "when", "where", "why", "how", "do", "does",
    "did", "can", "could", "should", "would", "i", "you", "it", "this",
    "that", "these", "those", "as", "if", "then", "than", "so", "such",
}


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with a small stopword list removed."""
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    """One retrievable passage from a source document."""

    doc_id: str
    chunk_index: int
    text: str

    @property
    def citation(self) -> str:
        return f"[{self.doc_id}:chunk-{self.chunk_index}]"


def chunk_text(doc_id: str, text: str, chunk_size: int = 60, overlap: int = 15) -> list[Chunk]:
    """Split a document into overlapping word-window chunks.

    Overlap keeps sentences that straddle a boundary retrievable from both
    neighbouring chunks. Chunk size is in words, which is crude but
    transparent and dependency-free.
    """
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("require chunk_size > overlap >= 0")
    words = text.split()
    if not words:
        return []
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), step):
        window = words[start:start + chunk_size]
        if not window:
            break
        chunks.append(Chunk(doc_id, len(chunks), " ".join(window)))
        if start + chunk_size >= len(words):
            break
    return chunks


def load_corpus(directory: str | Path) -> list[Chunk]:
    """Load every ``*.txt`` file in *directory* and chunk it."""
    chunks: list[Chunk] = []
    for path in sorted(Path(directory).glob("*.txt")):
        chunks.extend(chunk_text(path.stem, path.read_text(encoding="utf-8")))
    if not chunks:
        raise ValueError(f"no .txt documents found in {directory}")
    return chunks


class TfidfIndex:
    """TF-IDF vectoriser + cosine-similarity retrieval, from scratch."""

    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("cannot index an empty chunk list")
        self.chunks = chunks
        doc_freq: Counter[str] = Counter()
        term_freqs: list[Counter[str]] = []
        for chunk in chunks:
            counts = Counter(tokenize(chunk.text))
            term_freqs.append(counts)
            doc_freq.update(counts.keys())
        n = len(chunks)
        # Smoothed IDF: log((1 + N) / (1 + df)) + 1, as in scikit-learn.
        self.idf = {t: math.log((1 + n) / (1 + df)) + 1.0 for t, df in doc_freq.items()}
        self.vectors = [self._vectorise_counts(c) for c in term_freqs]

    def _vectorise_counts(self, counts: Counter[str]) -> dict[str, float]:
        vector = {
            term: (1.0 + math.log(count)) * self.idf.get(term, 0.0)
            for term, count in counts.items()
            if term in self.idf
        }
        norm = math.sqrt(sum(v * v for v in vector.values()))
        if norm == 0.0:
            return {}
        return {term: value / norm for term, value in vector.items()}

    def vectorise_query(self, query: str) -> dict[str, float]:
        """TF-IDF vector for a query, in the index's term space."""
        return self._vectorise_counts(Counter(tokenize(query)))

    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        """Return the *top_k* chunks by cosine similarity to *query*."""
        query_vector = self.vectorise_query(query)
        if not query_vector:
            return []
        scored = []
        for chunk, vector in zip(self.chunks, self.vectors):
            # Vectors are L2-normalised, so cosine similarity is a dot product.
            score = sum(query_vector[t] * vector.get(t, 0.0) for t in query_vector)
            if score > 0.0:
                scored.append((chunk, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


def extractive_answer(query: str, results: list[tuple[Chunk, float]], max_sentences: int = 3) -> str:
    """Compose an answer from the sentences most relevant to the query.

    Each selected sentence keeps its chunk citation, so every claim in the
    answer can be traced back to a source passage. This is deliberately
    extractive (no generative model): it cannot invent facts, at the cost
    of fluency.
    """
    if not results:
        return "No relevant passages found in the corpus for that question."
    query_terms = set(tokenize(query))
    candidates: list[tuple[float, str, str]] = []
    for chunk, chunk_score in results:
        for sentence in SENTENCE_RE.split(chunk.text):
            sentence = sentence.strip()
            if len(sentence) < 20:
                continue
            overlap = len(query_terms & set(tokenize(sentence)))
            if overlap < 2:
                continue
            candidates.append((chunk_score + 0.1 * overlap, sentence, chunk.citation))
    if not candidates:
        chunk, _ = results[0]
        return f"{chunk.text} {chunk.citation}"
    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen, seen = [], set()
    for _, sentence, citation in candidates:
        key = sentence.lower()
        if key in seen:
            continue
        seen.add(key)
        chosen.append(f"{sentence} {citation}")
        if len(chosen) >= max_sentences:
            break
    return " ".join(chosen)


def answer_question(index: TfidfIndex, query: str, top_k: int = 3) -> str:
    """Retrieve passages for *query* and return a cited extractive answer."""
    return extractive_answer(query, index.search(query, top_k=top_k))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question over a folder of .txt documents.")
    parser.add_argument("question", help="the question to answer")
    parser.add_argument("--corpus", default=str(Path(__file__).parent / "sample_corpus"),
                        help="folder of .txt documents (default: bundled sample corpus)")
    parser.add_argument("--top-k", type=int, default=3, help="passages to retrieve")
    parser.add_argument("--show-sources", action="store_true", help="print retrieved passages and scores")
    args = parser.parse_args()

    index = TfidfIndex(load_corpus(args.corpus))
    results = index.search(args.question, top_k=args.top_k)
    print(extractive_answer(args.question, results))
    if args.show_sources:
        print("\nSources:")
        for chunk, score in results:
            print(f"  {chunk.citation} score={score:.3f} :: {chunk.text[:120]}...")


if __name__ == "__main__":
    main()
