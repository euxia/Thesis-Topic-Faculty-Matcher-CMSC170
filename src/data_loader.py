"""Read the supplied dataset without modifying its source files."""

import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "dataset"


class DataError(ValueError):
    """A dataset record or generated manifest is invalid."""


def parse_bool(value, location):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.casefold() in {"true", "false"}:
        return value.casefold() == "true"
    raise DataError(f"{location}: expected True or False, got {value!r}.")


def require_text(record, field, location):
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise DataError(f"{location}: {field} must be nonempty text.")
    return value


def index_records(records, key, location):
    if not isinstance(records, list):
        raise DataError(f"{location}: expected a list of records.")
    indexed = {}
    for position, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise DataError(f"{location}, row {position}: expected a record.")
        identifier = require_text(record, key, f"{location}, row {position}")
        if identifier in indexed:
            raise DataError(f"{location}: duplicate {key} {identifier}.")
        indexed[identifier] = record
    return indexed


@dataclass
class LoadedDataset:
    faculty: dict
    documents: list
    warnings: list
    hashes: dict
    corpus_count: int


def load_dataset(directory=DEFAULT_DATASET):
    directory = Path(directory)
    filenames = ("dataset.json", "faculty_corpus.csv", "model_documents_deduped.csv")
    hashes = {}
    try:
        for filename in filenames:
            # Normalize line endings so Git's CRLF/LF conversion on checkout
            # does not change the hash of otherwise identical content.
            content = (directory / filename).read_bytes().replace(b"\r\n", b"\n")
            hashes[filename] = hashlib.sha256(content).hexdigest()
        with (directory / "dataset.json").open(encoding="utf-8-sig") as stream:
            payload = json.load(stream)
        tables = {}
        for filename in filenames[1:]:
            with (directory / filename).open(encoding="utf-8-sig", newline="") as stream:
                tables[filename] = list(csv.DictReader(stream))
    except (OSError, UnicodeError, json.JSONDecodeError, csv.Error) as exc:
        raise DataError(f"Cannot read dataset at {directory}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DataError("dataset.json: expected an object.")
    faculty = index_records(payload.get("faculty"), "faculty_id", "dataset.json faculty")
    for fid, profile in faculty.items():
        require_text(profile, "faculty_name", f"faculty {fid}")
    json_docs = index_records(payload.get("documents"), "record_id", "dataset.json documents")
    corpus = index_records(tables["faculty_corpus.csv"], "record_id", "faculty_corpus.csv")
    models = index_records(tables["model_documents_deduped.csv"], "record_id", "model_documents_deduped.csv")
    if set(corpus) != set(json_docs):
        raise DataError("dataset.json and faculty_corpus.csv: record IDs disagree.")
    bool_fields = {"is_synthetic", "evaluation_eligible", "excerpt_is_truncated"}
    normalized = {}
    warnings = []
    for rid, row in corpus.items():
        location = f"faculty_corpus.csv record {rid}"
        required = {"record_id", "faculty_id", "faculty_name", "work_id", "title", "document_text",
                    "data_split", "source_name", "source_url"} | bool_fields
        if required - row.keys():
            raise DataError(f"{location}: missing fields {', '.join(sorted(required - row.keys()))}.")
        normalized_row = dict(row)
        for key, value in row.items():
            if key not in json_docs[rid]:
                raise DataError(f"{location}: {key} missing from dataset.json.")
            other = json_docs[rid][key]
            if key in bool_fields:
                value = parse_bool(value, f"{location} {key}")
                other = parse_bool(other, f"dataset.json {rid} {key}")
            if value != other:
                raise DataError(f"{location}: {key} disagrees with dataset.json.")
            normalized_row[key] = value
        fid = require_text(row, "faculty_id", location)
        if fid not in faculty:
            raise DataError(f"{location}: unknown faculty_id {fid}.")
        if row.get("faculty_name") != faculty[fid]["faculty_name"]:
            raise DataError(f"{location}: faculty_name disagrees with profile {fid}.")
        for field in ("work_id", "title", "document_text", "data_split"):
            require_text(row, field, location)
        if row["data_split"] not in {"unassigned", "train_only"}:
            raise DataError(f"{location}: unsupported data_split {row['data_split']!r}.")
        if normalized_row["is_synthetic"] and (
            row["data_split"] != "train_only" or normalized_row["evaluation_eligible"]
        ):
            raise DataError(f"{location}: synthetic examples must be training-only and not evaluation-eligible.")
        if not row.get("source_url"):
            warnings.append(f"{rid}: direct source URL unavailable.")
        if row.get("quality_notes"):
            warnings.append(f"{rid}: {row['quality_notes']}")
        normalized[rid] = normalized_row
    documents, pairs = [], set()
    for rid, row in models.items():
        location = f"model_documents_deduped.csv record {rid}"
        required = {"record_id", "faculty_id", "faculty_name", "work_id", "text", "is_synthetic", "data_split", "source_type"}
        if required - row.keys():
            raise DataError(f"{location}: missing fields {', '.join(sorted(required - row.keys()))}.")
        if rid not in normalized:
            raise DataError(f"{location}: missing full-corpus record.")
        doc = dict(normalized[rid])
        require_text(row, "text", location)
        for key, value in row.items():
            target = "document_text" if key == "text" else key
            if key == "is_synthetic":
                value = parse_bool(value, f"{location} {key}")
            if target not in doc or value != doc[target]:
                raise DataError(f"{location}: {key} disagrees with full corpus.")
        pair = (doc["faculty_id"], doc["work_id"])
        if pair in pairs:
            raise DataError(f"{location}: duplicate faculty/work pair {pair}.")
        pairs.add(pair)
        doc["text"] = row["text"]
        documents.append(doc)
    if not documents:
        raise DataError("No model documents were supplied.")
    for fid, profile in faculty.items():
        if not profile.get("stated_interests", "").strip():
            warnings.append(f"{fid}: stated interests unavailable.")
    return LoadedDataset(faculty, documents, warnings, hashes, len(corpus))
