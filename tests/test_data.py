import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from src.data_loader import DEFAULT_DATASET, DataError, load_dataset, parse_bool
from src.splits import create_manifest, prepare_dataset, validate_manifest


class DataTests(unittest.TestCase):
    def test_actual_counts_and_leakage_boundaries(self):
        dataset = load_dataset()
        self.assertEqual((len(dataset.faculty), dataset.corpus_count, len(dataset.documents)), (6, 54, 52))
        self.assertEqual(sum(d["is_synthetic"] for d in dataset.documents), 6)
        manifest = create_manifest(dataset)
        self.assertEqual(manifest, create_manifest(dataset))
        self.assertEqual({k: len(v) for k, v in manifest["partitions"].items()},
                         {"train": 21, "validation": 5, "test": 10})
        self.assertEqual(len(manifest["excluded"]), 16)
        by_id = {d["record_id"]: d for d in dataset.documents}
        groups = [{by_id[r]["work_id"] for r in ids} for ids in manifest["partitions"].values()]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        for doc in dataset.documents:
            if doc["is_synthetic"]:
                self.assertIn(doc["record_id"], manifest["partitions"]["train"])

    def test_manifest_reuse_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = load_dataset()
            training, manifest = prepare_dataset(dataset, directory)
            self.assertEqual(len(training), 21)
            self.assertEqual(prepare_dataset(dataset, directory)[1], manifest)
            path = Path(directory) / "split_manifest.json"
            manifest["seed"] = 13
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(DataError, "stale or modified"):
                prepare_dataset(dataset, directory)

    def test_training_only_cannot_enter_test(self):
        dataset = load_dataset()
        manifest = create_manifest(dataset)
        synthetic_id = next(d["record_id"] for d in dataset.documents if d["is_synthetic"])
        manifest["partitions"]["train"].remove(synthetic_id)
        manifest["partitions"]["test"].append(synthetic_id)
        with self.assertRaisesRegex(DataError, "training-only"):
            validate_manifest(dataset, manifest)

    def test_strict_booleans(self):
        self.assertFalse(parse_bool("False", "fixture"))
        self.assertTrue(parse_bool(True, "fixture"))
        with self.assertRaises(DataError):
            parse_bool("yes", "fixture")

    def test_invalid_model_records_are_actionable(self):
        cases = [("faculty_id", "UNKNOWN"), ("text", ""), ("text", "Altered text"),
                 ("is_synthetic", "yes"), ("record_id", "UNKNOWN")]
        for field, value in cases:
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as directory:
                shutil.copytree(DEFAULT_DATASET, Path(directory) / "dataset")
                target = Path(directory) / "dataset" / "model_documents_deduped.csv"
                with target.open(encoding="utf-8-sig", newline="") as stream:
                    reader = csv.DictReader(stream)
                    fields, rows = reader.fieldnames, list(reader)
                rows[0][field] = value
                with target.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaises(DataError):
                    load_dataset(target.parent)
