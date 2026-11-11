import unittest
import numpy as np

from src.knn import cosine_similarity, rank_faculty


def docs(labels):
    return [{"record_id": f"R{i}", "faculty_id": label, "is_synthetic": bool(i % 2)}
            for i, label in enumerate(labels)]


class KnnTests(unittest.TestCase):
    def test_cosine_and_zero_vectors(self):
        np.testing.assert_allclose(cosine_similarity([2, 0], [[3, 4], [0, 0]]), [.6, 0])
        np.testing.assert_array_equal(cosine_similarity([0, 0], [[3, 4]]), [0])
        with self.assertRaises(ValueError):
            cosine_similarity([1, 2], [[1]])

    def test_hand_calculated_inverse_distance_votes(self):
        matrix = np.array([[.8, .6], [.6, .8], [0, 1]])
        ranking, neighbors = rank_faculty([1, 0], matrix, docs(["A", "B", "C"]), 3)
        self.assertEqual([r["faculty_id"] for r in ranking], ["A", "B"])
        np.testing.assert_allclose([r["score"] for r in ranking], [2 / 3, 1 / 3])
        np.testing.assert_allclose([n["weight"] for n in neighbors], [5, 2.5])

    def test_exact_match_only_and_provenance_equality(self):
        matrix = np.array([[1, 0], [1, 0], [.8, .6]])
        ranking, neighbors = rank_faculty([1, 0], matrix, docs(["B", "A", "C"]))
        self.assertEqual([r["faculty_id"] for r in ranking], ["A", "B"])
        self.assertEqual([n["weight"] for n in neighbors], [1, 1])
        self.assertEqual([r["score"] for r in ranking], [.5, .5])

    def test_neighbor_ties_and_insufficient_neighbors(self):
        records = [{"record_id": "Z", "faculty_id": "B"}, {"record_id": "A", "faculty_id": "A"}]
        ranking, neighbors = rank_faculty([1, 0], np.array([[.8, .6], [.8, .6]]), records, 1)
        self.assertEqual(ranking[0]["faculty_id"], "A")
        self.assertEqual(neighbors[0]["record_id"], "A")
        ranking, _ = rank_faculty([0, 0], np.eye(2), records, 7)
        self.assertEqual(ranking, [])
        with self.assertRaises(ValueError):
            rank_faculty([1, 0], np.eye(2), records, 0)
