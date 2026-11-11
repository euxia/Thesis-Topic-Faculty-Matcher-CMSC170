import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from src.model import build_model


class RecommendationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.model = build_model(output_dir=cls.directory.name)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_multiple_actual_data_queries_never_refit(self):
        model = self.model
        idf, vectors = model.vectorizer.idf.copy(), model.vectors.copy()
        queries = ["Papaya fruit maturity classification using image processing",
                   "Gamified programming exercises with badges and immediate feedback",
                   "Community infrastructure location optimization"]
        with patch.object(model.vectorizer, "fit", side_effect=AssertionError("unexpected refit")):
            for query in queries:
                result = model.recommend(query)
                self.assertEqual(result["status"], "matched")
                self.assertLessEqual(len(result["ranking"]), 3)
                self.assertAlmostEqual(sum(r["score"] for r in result["ranking"]), 1)
                for faculty in result["ranking"]:
                    self.assertTrue(faculty["matching_terms"])
                    self.assertTrue(faculty["supporting_documents"])
                    for doc in faculty["supporting_documents"]:
                        self.assertIn(doc["record_id"], model.manifest["partitions"]["train"])
                self.assertEqual(result, model.recommend(query))
        np.testing.assert_array_equal(idf, model.vectorizer.idf)
        np.testing.assert_array_equal(vectors, model.vectors)

    def test_explanations_are_shared_features_and_synthetic_candidate_works(self):
        model = self.model
        result = model.recommend("Gamified introductory programming platform")
        self.assertEqual(result["ranking"][0]["faculty_id"], "F005")
        by_id = {d["record_id"]: d for d in model.documents}
        query_terms = set(model.preprocessor.tokenize(result["title"]))
        for faculty in result["ranking"]:
            document_terms = set()
            for evidence in faculty["supporting_documents"]:
                doc = by_id[evidence["record_id"]]
                self.assertEqual(doc["faculty_id"], faculty["faculty_id"])
                self.assertEqual(doc["is_synthetic"], evidence["is_synthetic"])
                document_terms.update(model.preprocessor.tokenize(doc["text"]))
            for term in faculty["matching_terms"]:
                self.assertIn(term["term"], query_terms & document_terms)

    def test_invalid_input_and_no_evidence(self):
        for title in ("", " ", "!!!", "123", None):
            with self.subTest(title=title), self.assertRaises(ValueError):
                self.model.recommend(title)
        for title in ("the and", "zxqvbrplm"):
            result = self.model.recommend(title)
            self.assertEqual(result["status"], "insufficient_evidence")
            self.assertEqual(result["ranking"], [])

    def test_fit_support_and_held_out_exclusion(self):
        self.assertEqual(len(self.model.documents), 21)
        self.assertEqual({d["faculty_id"] for d in self.model.documents}, set(self.model.faculty))
        self.assertEqual(sum(d["is_synthetic"] for d in self.model.documents), 6)
        train = {d["record_id"] for d in self.model.documents}
        self.assertFalse(train & set(self.model.manifest["partitions"]["test"]))
        self.assertFalse(train & set(self.model.manifest["partitions"]["validation"]))
