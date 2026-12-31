import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

REQUIRED_TOP_LEVEL_KEYS = (
    "schema_version",
    "paths",
    "datasets",
    "gsm8k_split",
    "leakage_check",
    "integrity",
)


def load_data_config(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate configs/data.yaml."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError(  # noqa: TRY004
            f"Expected mapping in {config_path}, got {type(config).__name__}"
        )

    missing = [key for key in REQUIRED_TOP_LEVEL_KEYS if key not in config]
    if missing:
        raise ValueError(f"Missing required keys in {config_path}: {missing}")

    if config["schema_version"] != 1:
        raise ValueError(f"Unsupported schema_version: {config['schema_version']!r}")

    return config


def resolve_paths(
    config: Mapping[str, Any], repo_root: str | Path
) -> tuple[Path, Path]:
    """Resolve (prepared_dir, manifests_dir) relative to repo_root."""
    root = Path(repo_root)
    paths_cfg = config["paths"]
    return root / paths_cfg["prepared_dir"], root / paths_cfg["manifests_dir"]


def resolve_dataset_cfg(
    config: Mapping[str, Any],
    split_name: str,
) -> Mapping[str, Any]:
    """Resolve the dataset config entry for a direct or derived split name."""
    datasets_cfg = config["datasets"]
    if split_name in datasets_cfg:
        return datasets_cfg[split_name]

    split_cfg = config["gsm8k_split"]
    if split_name in (split_cfg["dev"]["name"], split_cfg["grpo_train"]["name"]):
        return datasets_cfg[split_cfg["source"]]

    raise KeyError(f"Cannot resolve dataset config for split {split_name!r}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(obj: Any) -> str:
    """Serialize object deterministically for comparison and hashing."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def extract_record_id(row: Mapping[str, Any], id_rule: Mapping[str, Any]) -> str:
    """Compute record ID according to id_rule in configs/data.yaml."""
    rule_type = id_rule["type"]
    column = id_rule["column"]

    if column not in row:
        raise KeyError(
            f"ID column {column!r} not found in row keys: {list(row.keys())}"
        )

    value = row[column]

    if rule_type == "column":
        if isinstance(value, str) and value:
            return value
        if id_rule.get("cast") == "str" and type(value) is int:
            return str(value)
        raise TypeError(f"Invalid ID in column {column!r}: {value!r}")

    if rule_type == "sha256":
        if not isinstance(value, str):
            raise TypeError(
                f"Expected string for sha256 ID column {column!r}, got {type(value).__name__}"
            )
        return sha256_text(value)

    raise ValueError(f"Unsupported id_rule.type: {rule_type!r}")


def load_hf_rows(dataset_cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Load a pinned Hugging Face Datasets split as plain dict rows."""
    from datasets import load_dataset

    dataset = load_dataset(
        dataset_cfg["dataset_id"],
        dataset_cfg.get("config"),
        split=dataset_cfg["split"],
        revision=dataset_cfg["revision"],
    )
    return [dict(row) for row in dataset]


def build_records(
    rows: Iterable[Mapping[str, Any]],
    dataset_cfg: Mapping[str, Any],
    *,
    transform: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    fail_on_duplicate_id: bool = True,
    fail_on_expected_count_mismatch: bool = True,
) -> list[dict[str, Any]]:
    """Apply transform first, then attach deterministic IDs and check duplicates.

    IDs are computed from the transformed record so that they always correspond
    to the final saved content, and duplicates introduced by the transform are
    detected.
    """
    id_rule = dataset_cfg["id_rule"]
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for row in rows:
        record = dict(row)
        if transform is not None:
            record = dict(transform(record))

        record_id = extract_record_id(record, id_rule)
        if record_id in seen_ids:
            if fail_on_duplicate_id:
                raise ValueError(f"Duplicate record ID: {record_id}")
            continue
        seen_ids.add(record_id)

        record["id"] = record_id
        records.append(record)

    expected = dataset_cfg.get("expected_num_examples")
    if (
        fail_on_expected_count_mismatch
        and expected is not None
        and len(records) != expected
    ):
        raise ValueError(
            f"Expected {expected} examples for {dataset_cfg.get('dataset_id')}/"
            f"{dataset_cfg.get('split')}, got {len(records)}"
        )

    return records


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> str:
    """Write rows as deterministic UTF-8 JSONL and return file SHA-256."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(canonical_json(row))
            f.write("\n")
    return sha256_file(out_path)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")  # noqa: TRY004
            rows.append(item)
    return rows


def write_json(path: str | Path, data: Any) -> str:
    """Write deterministic pretty UTF-8 JSON and return file SHA-256."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    return sha256_file(out_path)


def write_split(
    name: str,
    records: Iterable[Mapping[str, Any]],
    dataset_cfg: Mapping[str, Any],
    prepared_dir: str | Path,
    manifests_dir: str | Path,
) -> dict[str, Any]:
    """Write a deterministic dataset split, its sorted ID list, and metadata."""
    rows = [dict(record) for record in records]
    seen_ids: set[str] = set()
    for record in rows:
        if "id" not in record:
            raise KeyError(
                f"Record is missing required 'id' field: {list(record.keys())}"
            )
        record_id = record["id"]
        if not isinstance(record_id, str) or not record_id:
            raise ValueError(f"Invalid record ID in split {name!r}: {record_id!r}")
        if record_id in seen_ids:
            raise ValueError(f"Duplicate record ID in split {name!r}: {record_id!r}")
        seen_ids.add(record_id)

    rows.sort(key=lambda record: record["id"])
    ids = [record["id"] for record in rows]

    prepared_path = Path(prepared_dir)
    manifest_path = Path(manifests_dir)
    data_filename = f"{name}.jsonl"
    ids_filename = f"{name}.ids.json"
    metadata_filename = f"{name}.metadata.json"

    data_sha256 = write_jsonl(prepared_path / data_filename, rows)
    ids_sha256 = write_json(manifest_path / ids_filename, ids)

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "name": name,
        "dataset_id": dataset_cfg["dataset_id"],
        "revision": dataset_cfg["revision"],
        "split": dataset_cfg["split"],
        "num_records": len(rows),
        "data_file": data_filename,
        "data_sha256": data_sha256,
        "ids_file": ids_filename,
        "ids_sha256": ids_sha256,
    }
    if dataset_cfg.get("config") is not None:
        metadata["config"] = dataset_cfg["config"]

    write_json(manifest_path / metadata_filename, metadata)
    return metadata
