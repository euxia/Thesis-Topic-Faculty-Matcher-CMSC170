import unittest
import numpy as np

from src.tfidf import TfidfVectorizer


class TfidfTests(unittest.TestCase):
    def test_hand_calculated_weights_and_unseen_query(self):
        vectorizer = TfidfVectorizer()
        actual = vectorizer.fit_transform([["cat", "cat", "dog"], ["dog"]])
        rare_idf = np.log(3 / 2) + 1
        raw = np.array([(1 + np.log(2)) * rare_idf, 1.0])
        np.testing.assert_allclose(vectorizer.idf, [rare_idf, 1.0], rtol=1e-12)
        np.testing.assert_allclose(actual[0], raw / np.linalg.norm(raw), rtol=1e-12)
        np.testing.assert_allclose(actual[1], [0, 1])
        vocabulary, idf = dict(vectorizer.vocabulary), vectorizer.idf.copy()
        np.testing.assert_array_equal(vectorizer.transform([["unknown"], []]), np.zeros((2, 2)))
        self.assertEqual(vocabulary, vectorizer.vocabulary)
        np.testing.assert_array_equal(idf, vectorizer.idf)
        self.assertEqual(vectorizer.transform([]).shape, (0, 2))

    def test_zero_training_row_and_fit_errors(self):
        vectorizer = TfidfVectorizer()
        with self.assertRaises(ValueError):
            vectorizer.transform([["word"]])
        for documents in ([], [[]]):
            with self.assertRaises(ValueError):
                vectorizer.fit(documents)
        matrix = vectorizer.fit_transform([[], ["word"]])
        np.testing.assert_array_equal(matrix, [[0], [1]])
