"""Small TF-IDF search: rank texts by the words they share with a question.

Written directly with numpy because a day holds only a few hundred short texts, so a full
machine-learning library is not needed.
"""

from __future__ import annotations

import re

import numpy as np

STOP_WORDS = frozenset(
    "a about after all also am an and any anyone anything are around as at be been before between "
    "but by can could did do does during for from had has have he her his how i in into is it its "
    "me more my near no not nothing of on or other our out over please she show so some something "
    "that the their them then there they this to today up was we were what when where which who "
    "will with would you your".split()
)


def tokenize(text: str) -> list[str]:
    """Split text into words, dropping common ones and simple endings (climbing -> climb)."""
    words = [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOP_WORDS]
    # "parking" is a zone, so it must not turn into the same word as "parked".
    return [w if w == "parking" else re.sub(r"(?<=\w{3})(?:ing|ed|s)$", "", w) for w in words]


class TfidfSearch:
    """Scores a fixed list of texts against a question."""

    def __init__(self, texts: list[str]) -> None:
        """Count words and weight the rare ones more heavily."""
        documents = [tokenize(text) for text in texts]
        words = sorted({word for document in documents for word in document})
        self._column = {word: number for number, word in enumerate(words)}
        counts = self._count(documents)
        self._idf = np.log((1 + len(texts)) / (1 + (counts > 0).sum(axis=0))) + 1
        self._matrix = _normalise(counts * self._idf)
        self._has_word = counts > 0

    def scores(self, question: str) -> np.ndarray:
        """One score from 0 to 1 per text.

        Cosine similarity is multiplied by the share of the question that the text covers.
        Otherwise a short text matching one common word can rival a full match.
        """
        query = self._count([tokenize(question)])[0] * self._idf
        if not query.any():
            return np.zeros(len(self._matrix))
        coverage = self._has_word @ query / query.sum()
        return self._matrix @ _normalise(query[np.newaxis])[0] * coverage

    def _count(self, documents: list[list[str]]) -> np.ndarray:
        """Word counts, one row per document. Unknown words are ignored."""
        counts = np.zeros((len(documents), len(self._column)))
        for row, document in enumerate(documents):
            for word in document:
                if word in self._column:
                    counts[row, self._column[word]] += 1
        return counts


def _normalise(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to length 1, leaving empty rows as they are."""
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(lengths == 0, 1, lengths)
