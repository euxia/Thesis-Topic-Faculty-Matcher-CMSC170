"""Interface-independent orchestration; a fitted instance serves many queries."""

import hashlib
import json

from .data_loader import DEFAULT_DATASET, load_dataset
from .explanations import explain
from .knn import rank_faculty
from .preprocessing import Preprocessor, TOKEN_RE
from .splits import DEFAULT_PROCESSED, prepare_dataset
from .tfidf import TfidfVectorizer


class FacultyMatcher:
    def __init__(self, faculty, documents, k=3):
        self.faculty = faculty
        self.documents = documents
        self.k = k
        self.preprocessor = Preprocessor()
        self.vectorizer = TfidfVectorizer()
        tokenized = [self.preprocessor.tokenize(doc["text"]) for doc in documents]
        self.vectors = self.vectorizer.fit_transform(tokenized)
        self.zero_vector_ids = [d["record_id"] for d, tokens in zip(documents, tokenized) if not tokens]
        self.vectors.setflags(write=False)
        self.model_version = f"mvp-unigram-k{k}"
        self.manifest = None
        self.warnings = []

    def recommend(self, title, description=""):
        if not isinstance(title, str) or not title.strip() or not any(
            any(char.isalpha() for char in word) for word in TOKEN_RE.findall(title)
        ):
            raise ValueError("Enter a thesis title containing at least one word.")
        if not isinstance(description, str):
            raise ValueError("Description must be text.")
        text = title.strip() + " " + description.strip()
        tokens, surfaces = self.preprocessor.process(text)
        query = self.vectorizer.transform([tokens])[0]
        ranking, neighbors = rank_faculty(query, self.vectors, self.documents, self.k)
        for result in ranking:
            fid = result["faculty_id"]
            result["faculty_name"] = self.faculty[fid]["faculty_name"]
            result.update(explain(fid, query, self.vectors, self.documents, neighbors,
                                  self.vectorizer.terms, surfaces))
        return {"status": "matched" if ranking else "insufficient_evidence",
                "title": title.strip(), "description": description.strip(),
                "model_version": self.model_version, "ranking": ranking,
                "message": "" if ranking else "Insufficient evidence. Add specific methods, applications, or research keywords."}


def build_model(dataset_dir=DEFAULT_DATASET, output_dir=DEFAULT_PROCESSED):
    dataset = load_dataset(dataset_dir)
    training, manifest = prepare_dataset(dataset, output_dir)
    model = FacultyMatcher(dataset.faculty, training)
    model.manifest = manifest
    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:12]
    model.model_version += "-" + identity
    model.warnings = dataset.warnings + [f"{rid}: no usable training features." for rid in model.zero_vector_ids]
    return model
