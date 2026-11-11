"""Custom cosine similarity and distance-weighted document-neighbor voting."""

import numpy as np

EPSILON = 1e-8
EXACT_TOLERANCE = 1e-12


def cosine_similarity(query, vectors):
    """Cosine similarity, including explicit zero-vector handling."""
    query = np.asarray(query, dtype=float)
    vectors = np.asarray(vectors, dtype=float)
    if query.ndim != 1 or vectors.ndim != 2 or vectors.shape[1] != len(query):
        raise ValueError("Query and training vector dimensions disagree.")
    if not np.isfinite(query).all() or not np.isfinite(vectors).all():
        raise ValueError("Vectors must contain finite values.")
    denominator = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)
    values = np.zeros(len(vectors))
    np.divide(vectors @ query, denominator, out=values, where=denominator != 0)
    return np.clip(values, -1.0, 1.0)


def rank_faculty(query, vectors, documents, k=3):
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer.")
    similarities = cosine_similarity(query, vectors)
    if len(similarities) != len(documents):
        raise ValueError("Training vectors and document metadata disagree.")
    indices = sorted((i for i, s in enumerate(similarities) if s > 0),
                     key=lambda i: (-similarities[i], documents[i]["record_id"]))[:k]
    exact = [i for i in indices if 1 - similarities[i] <= EXACT_TOLERANCE]
    if exact:
        indices = exact
    neighbors, totals, best = [], {}, {}
    for i in indices:
        similarity = float(similarities[i])
        weight = 1.0 if exact else 1.0 / max(1.0 - similarity, EPSILON)
        fid = documents[i]["faculty_id"]
        neighbors.append({"index": i, "record_id": documents[i]["record_id"],
                          "faculty_id": fid, "similarity": similarity, "weight": weight})
        totals[fid] = totals.get(fid, 0.0) + weight
        best[fid] = max(best.get(fid, 0.0), similarity)
    total = sum(totals.values())
    ranking = [{"faculty_id": fid, "score": vote / total, "best_similarity": best[fid]}
               for fid, vote in totals.items()]
    ranking.sort(key=lambda r: (-r["score"], -r["best_similarity"], r["faculty_id"]))
    return ranking, neighbors
