from __future__ import annotations

import math
import re
from collections import Counter

from app.models import PaperChunk

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "and", "or", "but", "if", "this", "that", "these", "those", "it", "its",
    "what", "which", "who", "how", "why", "when", "where", "does", "do", "did",
    "can", "could", "should", "would", "paper", "about", "using", "used",
}

_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_\-\.]*|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """Mixed English/number + Chinese character/bigram tokenizer."""
    tokens: list[str] = []
    for match in _TOKEN_RE.findall(text.lower()):
        if re.match(r"^[\u4e00-\u9fff]+$", match):
            # Include both unigrams and bigrams for Chinese recall without heavy deps
            for ch in match:
                tokens.append(ch)
            for i in range(len(match) - 1):
                tokens.append(match[i : i + 2])
        else:
            if len(match) > 1 and match not in _STOPWORDS:
                tokens.append(match)
                if "." in match or "-" in match or "_" in match:
                    for part in re.split(r"[.\-_]", match):
                        if len(part) > 1 and part not in _STOPWORDS:
                            tokens.append(part)
    return tokens


class BM25Retriever:
    """Lightweight BM25 + section boost retriever over paper chunks."""

    def __init__(self, chunks: list[PaperChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(f"{c.section} {c.text}") for c in chunks]
        self.doc_freqs = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avg_dl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0

        df: Counter[str] = Counter()
        for freqs in self.doc_freqs:
            for term in freqs:
                df[term] += 1
        n_docs = len(chunks)
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 4) -> list[tuple[PaperChunk, float]]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks:
            return []

        q_unique = list(dict.fromkeys(q_tokens))
        scored: list[tuple[PaperChunk, float]] = []
        for idx, chunk in enumerate(self.chunks):
            freqs = self.doc_freqs[idx]
            dl = self.doc_lens[idx]
            score = 0.0
            section_lower = chunk.section.lower()
            for term in q_unique:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avg_dl, 1.0)))
                score += idf * ((tf * (self.k1 + 1.0)) / max(denom, 1e-6))
                if term in section_lower:
                    score += 0.35 * idf
            if score > 0:
                scored.append((chunk, round(score, 4)))

        scored.sort(key=lambda item: item[1], reverse=True)
        if not scored:
            # Fallback to the opening chunks so the caller always gets inspectable context
            return [(c, 0.0) for c in self.chunks[:top_k]]
        return scored[:top_k]
