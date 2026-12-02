import unittest

from src.evaluate import KeywordBaseline, evaluate, score


class EvaluationTests(unittest.TestCase):
    def test_keyword_baseline_counts_distinct_unstemmed_words(self):
        docs = [{"faculty_id": "F001", "text": "Image processing of mangoes"},
                {"faculty_id": "F002", "text": "Mango imaging and image grading"}]
        baseline = KeywordBaseline(docs, frozenset({"of", "and"}))
        self.assertEqual(baseline.rank("image image grading"), ["F002", "F001"])
        self.assertEqual(baseline.rank("mangoes"), ["F001"])  # no stemming: "mango" != "mangoes"
        self.assertEqual(baseline.rank("of and"), [])

    def test_metrics(self):
        cases = [{"truth": "A", "predicted": "A", "rank_of_truth": 1},
                 {"truth": "A", "predicted": "B", "rank_of_truth": 2},
                 {"truth": "B", "predicted": "none", "rank_of_truth": None},
                 {"truth": "B", "predicted": "A", "rank_of_truth": 4}]
        result = score(cases, ["A", "B"])
        self.assertEqual(result["top1_accuracy"], 0.25)
        self.assertEqual(result["top3_hit_rate"], 0.5)
        self.assertAlmostEqual(result["mrr"], (1 + 0.5 + 0 + 0.25) / 4)
        self.assertEqual(result["no_answer"], 1)
        self.assertEqual(result["confusion_matrix"]["B"], {"A": 1, "B": 0, "none": 1})

    def test_reported_results_are_reproduced(self):
        results = evaluate()["partitions"]
        test = results["test_title_and_abstract"]
        self.assertEqual((test["knn"]["n"], test["knn"]["top1_accuracy"], test["knn"]["top3_hit_rate"]),
                         (10, 0.6, 0.8))
        self.assertEqual(test["keyword_baseline"]["top1_accuracy"], 0.5)
        self.assertEqual(results["validation_title_only"]["knn"]["no_answer"], 2)


if __name__ == "__main__":
    unittest.main()
