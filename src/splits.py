"""Deterministic single-label partitions, with synthetic examples in training."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from .data_loader import DataError, PROJECT_ROOT

ALLOCATION = {
    "F001": (5, 2, 3), "F002": (1, 0, 1), "F003": (2, 1, 2),
    "F004": (5, 1, 3), "F005": (0, 0, 0), "F006": (2, 1, 1),
}
DEFAULT_PROCESSED = PROJECT_ROOT / "data" / "processed"


def create_manifest(dataset, seed=42):
    groups = defaultdict(list)
    for doc in dataset.documents:
        groups[doc["work_id"]].append(doc)
    partitions = {name: [] for name in ("train", "validation", "test")}
    excluded, real = [], defaultdict(list)
    for work_id, docs in sorted(groups.items()):
        if len({doc["faculty_id"] for doc in docs}) > 1:
            excluded.extend({"record_id": d["record_id"], "work_id": work_id,
                             "reason": "multiple faculty labels"} for d in docs)
            continue
        for doc in docs:
            if doc["is_synthetic"] or doc["data_split"] == "train_only":
                partitions["train"].append(doc["record_id"])
            elif doc["evaluation_eligible"]:
                real[doc["faculty_id"]].append(doc)
            else:
                raise DataError(f"{doc['record_id']}: non-evaluation record must be train_only.")
    if set(dataset.faculty) != set(ALLOCATION):
        raise DataError("Faculty IDs changed. Review the split allocation before preparing this dataset.")
    rng = random.Random(seed)
    for fid, allocation in sorted(ALLOCATION.items()):
        docs = sorted(real[fid], key=lambda d: d["work_id"])
        if len(docs) != sum(allocation):
            raise DataError(f"{fid}: expected {sum(allocation)} eligible real works, found {len(docs)}. Review split allocation.")
        rng.shuffle(docs)
        start = 0
        for name, count in zip(partitions, allocation):
            partitions[name].extend(doc["record_id"] for doc in docs[start:start + count])
            start += count
    for ids in partitions.values():
        ids.sort()
    manifest = {"schema_version": 1, "seed": seed, "source_hashes": dataset.hashes,
                "partitions": partitions, "excluded": excluded}
    validate_manifest(dataset, manifest)
    return manifest


def validate_manifest(dataset, manifest):
    by_id = {doc["record_id"]: doc for doc in dataset.documents}
    seen, work_partition = set(), {}
    for name, ids in manifest["partitions"].items():
        for rid in ids:
            if rid in seen or rid not in by_id:
                raise DataError(f"Split contains duplicate or unknown record {rid}.")
            seen.add(rid)
            doc = by_id[rid]
            wid = doc["work_id"]
            if wid in work_partition and work_partition[wid] != name:
                raise DataError(f"Work {wid} leaks across partitions.")
            work_partition[wid] = name
            if name != "train" and (doc["is_synthetic"] or not doc["evaluation_eligible"] or doc["data_split"] == "train_only"):
                raise DataError(f"{rid}: training-only record in {name}.")
    for item in manifest["excluded"]:
        rid = item["record_id"]
        if rid in seen or rid not in by_id:
            raise DataError(f"Invalid exclusion for {rid}.")
        seen.add(rid)
    if seen != set(by_id):
        raise DataError("Split does not account for every modeling record.")
    support = {by_id[rid]["faculty_id"] for rid in manifest["partitions"]["train"]}
    if support != set(dataset.faculty):
        raise DataError("Each candidate faculty must have training support.")


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_dataset(dataset, output_dir=DEFAULT_PROCESSED):
    manifest = create_manifest(dataset)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "split_manifest.json"
    if path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DataError(f"Cannot read {path}: {exc}") from exc
        if saved != manifest:
            raise DataError(f"{path} is stale or modified. Review dataset changes and move the old manifest aside before regenerating.")
    else:
        write_json(path, manifest)
    train_ids = set(manifest["partitions"]["train"])
    training = [d for d in dataset.documents if d["record_id"] in train_ids]
    training.sort(key=lambda d: d["record_id"])
    summary = {
        "faculty_count": len(dataset.faculty), "full_corpus_rows": dataset.corpus_count,
        "model_rows": len(dataset.documents), "synthetic_model_rows": sum(d["is_synthetic"] for d in dataset.documents),
        "partition_counts": {k: len(v) for k, v in manifest["partitions"].items()},
        "excluded_rows": len(manifest["excluded"]),
        "training_support": dict(sorted(Counter(d["faculty_id"] for d in training).items())),
        "warnings": dataset.warnings, "source_hashes": dataset.hashes,
    }
    write_json(output_dir / "data_summary.json", summary)
    return training, manifest
