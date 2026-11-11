"""Evidence from precisely the neighbors used for a faculty's vote."""

import numpy as np


def explain(faculty_id, query, vectors, documents, neighbors, terms, surfaces):
    supporters = [n for n in neighbors if n["faculty_id"] == faculty_id]
    contributions = np.zeros(len(terms))
    for neighbor in supporters:
        contributions += query * vectors[neighbor["index"]] * neighbor["weight"]
    indices = sorted((i for i, value in enumerate(contributions) if value > 0),
                     key=lambda i: (-contributions[i], terms[i]))[:5]
    matching_terms = [{"term": terms[i], "display": surfaces.get(terms[i], terms[i]),
                       "contribution": float(contributions[i])} for i in indices]
    evidence = []
    for neighbor in supporters[:3]:
        doc = documents[neighbor["index"]]
        evidence.append({key: doc.get(key, "") for key in (
            "record_id", "work_id", "title", "publication_year", "source_name", "source_url",
            "is_synthetic", "excerpt_is_truncated", "quality_notes")})
        evidence[-1]["similarity"] = neighbor["similarity"]
    return {"matching_terms": matching_terms, "supporting_documents": evidence}
