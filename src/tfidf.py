"""Custom sublinear TF, smoothed IDF and L2 normalization."""

from collections import Counter
import numpy as np


class TfidfVectorizer:
    def __init__(self):
        self.vocabulary = None
        self.terms = ()
        self.idf = None

    def fit(self, documents):
        documents = list(documents)
        if not documents:
            raise ValueError("Cannot fit TF-IDF without training documents.")
        frequency = Counter(term for doc in documents for term in set(doc))
        if not frequency:
            raise ValueError("Training documents have no usable vocabulary.")
        self.terms = tuple(sorted(frequency))
        self.vocabulary = {term: i for i, term in enumerate(self.terms)}
        self.idf = np.array([np.log((1 + len(documents)) / (1 + frequency[t])) + 1 for t in self.terms])
        self.idf.setflags(write=False)
        return self

    def transform(self, documents):
        if self.vocabulary is None:
            raise ValueError("Fit TF-IDF before transforming text.")
        documents = list(documents)
        result = np.zeros((len(documents), len(self.terms)), dtype=float)
        for row, tokens in enumerate(documents):
            for term, count in Counter(tokens).items():
                column = self.vocabulary.get(term)
                if column is not None:
                    result[row, column] = (1 + np.log(count)) * self.idf[column]
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        np.divide(result, norms, out=result, where=norms != 0)
        return result

    def fit_transform(self, documents):
        documents = list(documents)
        return self.fit(documents).transform(documents)
