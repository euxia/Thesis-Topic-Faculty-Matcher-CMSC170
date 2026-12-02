"""Reproduce the held-out evaluation: k-NN versus a keyword-lookup baseline.

Run from the project folder:

    python -m src.evaluate

Writes reports/evaluation_results.json. Each validation and test paper is used
as a query twice: title + abstract, and title only. The true label is the
paper's author (faculty_id). Neither system sees these papers during training.
"""

from collections import defaultdict
import argparse
import json
from pathlib import Path
from statistics import mean
import unicodedata

from .data_loader import PROJECT_ROOT, load_dataset
from .model import build_model
from .preprocessing import TOKEN_RE

DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "evaluation_results.json"
PARTITIONS = ("test", "validation")
QUERY_FORMS = ("title_and_abstract", "title_only")
EDGE_CASES = (
    ("blank title", ""),
    ("punctuation only", "!!! ???"),
    ("zero vocabulary overlap", "Basketball jersey colour preferences of teenagers"),
    ("new wording, shares key words", "Neural network ripeness estimation for mangoes"),
    ("synonyms only (photographs ~ imaging)", "Spotting sick crops from photographs"),
    ("out of scope but overlapping words", "Deep learning for plant disease detection using images"),
    ("single generic word", "system"),
    ("Filipino-language title", "Pagsusuri ng kalidad ng saging gamit ang larawan"),
)


class KeywordBaseline:
    """Rank faculty by the number of distinct query words found in their training papers.

    Lower-cased, stopwords and pure numbers removed, no stemming, no weighting
    and no similarity measure. Ties are broken by faculty ID.
    """

    def __init__(self, documents, stopwords):
        self.stopwords = stopwords
        self.vocabulary = defaultdict(set)
        for doc in documents:
            self.vocabulary[doc["faculty_id"]] |= self.words(doc["text"])

    def words(self, text):
        tokens = TOKEN_RE.findall(unicodedata.normalize("NFKC", text).casefold())
        return {w for w in tokens if w not in self.stopwords and not w.isdecimal()}

    def rank(self, text):
        query = self.words(text)
        scores = {fid: len(query & vocab) for fid, vocab in self.vocabulary.items()}
        return [fid for fid, score in sorted(scores.items(), key=lambda x: (-x[1], x[0])) if score > 0]


def knn_rank(model, title, description=""):
    try:
        return [r["faculty_id"] for r in model.recommend(title, description)["ranking"]]
    except ValueError:
        return []


def query_parts(doc, form):
    if form == "title_only":
        return doc["title"], ""
    return doc["title"], doc.get("abstract") or doc.get("abstract_excerpt") or ""


def score(cases, faculty_ids):
    n = len(cases)
    matrix = {t: {p: 0 for p in (*faculty_ids, "none")} for t in faculty_ids}
    for case in cases:
        matrix[case["truth"]][case["predicted"]] += 1
    return {
        "n": n,
        "top1_accuracy": sum(c["rank_of_truth"] == 1 for c in cases) / n,
        "top3_hit_rate": sum(c["rank_of_truth"] is not None and c["rank_of_truth"] <= 3 for c in cases) / n,
        "mrr": mean(1 / c["rank_of_truth"] if c["rank_of_truth"] else 0.0 for c in cases),
        "no_answer": sum(c["predicted"] == "none" for c in cases),
        "confusion_matrix": matrix,
        "cases": cases,
    }


def case_result(doc, ranking):
    truth = doc["faculty_id"]
    return {"record_id": doc["record_id"], "truth": truth,
            "predicted": ranking[0] if ranking else "none", "top3": ranking[:3],
            "rank_of_truth": ranking.index(truth) + 1 if truth in ranking else None}


def describe_knn(model, query):
    try:
        result = model.recommend(query)
    except ValueError as exc:
        return f"error: {exc}"
    if not result["ranking"]:
        return result["message"]
    return ", ".join(f"{r['faculty_id']} {r['score']:.2f}" for r in result["ranking"])


def evaluate(model=None):
    model = model or build_model()
    dataset = load_dataset()
    by_id = {doc["record_id"]: doc for doc in dataset.documents}
    baseline = KeywordBaseline(model.documents, model.preprocessor.stopwords)
    faculty_ids = sorted(model.faculty)
    partitions = {}
    for partition in PARTITIONS:
        docs = [by_id[rid] for rid in model.manifest["partitions"][partition]]
        for form in QUERY_FORMS:
            knn_cases, base_cases = [], []
            for doc in docs:
                title, description = query_parts(doc, form)
                knn_cases.append(case_result(doc, knn_rank(model, title, description)))
                base_cases.append(case_result(doc, baseline.rank(f"{title} {description}")))
            partitions[f"{partition}_{form}"] = {"knn": score(knn_cases, faculty_ids),
                                                 "keyword_baseline": score(base_cases, faculty_ids)}
    edge_cases = [{"case": name, "query": query, "knn": describe_knn(model, query),
                   "keyword_baseline": baseline.rank(query)[:3]} for name, query in EDGE_CASES]
    return {"model_version": model.model_version, "partitions": partitions, "edge_cases": edge_cases}


def print_summary(results):
    print(f"Model: {results['model_version']}")
    print(f"{'Query set':<36}{'System':<18}{'Top-1':>7}{'Top-3':>7}{'MRR':>7}{'None':>6}")
    for name, systems in results["partitions"].items():
        for system, m in systems.items():
            label = f"{name} ({m['n']})"
            print(f"{label:<36}{system:<18}{m['top1_accuracy']:>7.2f}{m['top3_hit_rate']:>7.2f}"
                  f"{m['mrr']:>7.2f}{m['no_answer']:>6}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Reproduce the k-NN vs keyword baseline evaluation.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="where to write the JSON results")
    args = parser.parse_args(argv)
    results = evaluate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print_summary(results)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
