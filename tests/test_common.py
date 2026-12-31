import json
from pathlib import Path

import pytest
import yaml

from sft_grpo_ablation.data.common import (
    REQUIRED_TOP_LEVEL_KEYS,
    build_records,
    canonical_json,
    extract_record_id,
    load_data_config,
    load_hf_rows,
    read_jsonl,
    resolve_dataset_cfg,
    resolve_paths,
    sha256_bytes,
    sha256_file,
    sha256_text,
    write_json,
    write_jsonl,
    write_split,
)


def _minimal_config() -> dict:
    return {
        "schema_version": 1,
        "paths": {"prepared_dir": "data/prepared", "manifests_dir": "manifests"},
        "datasets": {},
        "gsm8k_split": {},
        "leakage_check": {},
        "integrity": {},
    }


def _write_yaml(path: Path, data: object) -> Path:
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


class TestLoadDataConfig:
    def test_loads_valid_config(self, tmp_path: Path) -> None:
        config = _minimal_config()
        config["datasets"] = {"gsm8k_train": {"dataset_id": "openai/gsm8k"}}
        path = _write_yaml(tmp_path / "data.yaml", config)

        loaded = load_data_config(path)

        assert loaded == config

    def test_accepts_str_path(self, tmp_path: Path) -> None:
        path = _write_yaml(tmp_path / "data.yaml", _minimal_config())

        assert load_data_config(str(path))["schema_version"] == 1

    @pytest.mark.parametrize("missing_key", REQUIRED_TOP_LEVEL_KEYS)
    def test_missing_required_key_raises(
        self, tmp_path: Path, missing_key: str
    ) -> None:
        config = _minimal_config()
        del config[missing_key]
        path = _write_yaml(tmp_path / "data.yaml", config)

        with pytest.raises(ValueError, match="Missing required keys"):
            load_data_config(path)

    @pytest.mark.parametrize("raw", ["[]\n", "hello\n", "42\n", "\n"])
    def test_non_mapping_config_raises(self, tmp_path: Path, raw: str) -> None:
        path = tmp_path / "data.yaml"
        path.write_text(raw, encoding="utf-8")

        with pytest.raises(ValueError, match="Expected mapping"):
            load_data_config(path)

    @pytest.mark.parametrize("version", [0, 2, "1", None])
    def test_unsupported_schema_version_raises(
        self, tmp_path: Path, version: object
    ) -> None:
        config = _minimal_config()
        config["schema_version"] = version
        path = _write_yaml(tmp_path / "data.yaml", config)

        with pytest.raises(ValueError, match="Unsupported schema_version"):
            load_data_config(path)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_data_config(tmp_path / "missing.yaml")


class TestResolvePaths:
    def test_resolves_relative_to_repo_root(self, tmp_path: Path) -> None:
        config = _minimal_config()

        prepared, manifests = resolve_paths(config, tmp_path)

        assert prepared == tmp_path / "data/prepared"
        assert manifests == tmp_path / "manifests"

    def test_accepts_str_repo_root(self, tmp_path: Path) -> None:
        config = _minimal_config()

        prepared, manifests = resolve_paths(config, str(tmp_path))

        assert isinstance(prepared, Path)
        assert isinstance(manifests, Path)
        assert prepared == tmp_path / "data/prepared"

    def test_absolute_paths_override_root(self, tmp_path: Path) -> None:
        prepared_dir = tmp_path / "abs_prepared"
        manifests_dir = tmp_path / "abs_manifests"
        config = {
            "paths": {
                "prepared_dir": str(prepared_dir),
                "manifests_dir": str(manifests_dir),
            }
        }

        prepared, manifests = resolve_paths(config, tmp_path / "other_root")

        assert prepared == prepared_dir
        assert manifests == manifests_dir


class TestResolveDatasetCfg:
    def test_resolves_direct_split(self) -> None:
        config = {
            "datasets": {
                "sft_train": {"dataset_id": "org/sft"},
                "gsm8k_train": {"dataset_id": "org/gsm8k"},
                "test_gsm8k": {"dataset_id": "org/test"},
            },
            "gsm8k_split": {
                "source": "gsm8k_train",
                "dev": {"name": "gsm8k_dev"},
                "grpo_train": {"name": "gsm8k_grpo_train"},
            },
        }

        assert resolve_dataset_cfg(config, "sft_train") is config["datasets"]["sft_train"]
        assert (
            resolve_dataset_cfg(config, "test_gsm8k")
            is config["datasets"]["test_gsm8k"]
        )

    @pytest.mark.parametrize("split_name", ["gsm8k_dev", "gsm8k_grpo_train"])
    def test_resolves_derived_gsm8k_splits(self, split_name: str) -> None:
        config = {
            "datasets": {
                "gsm8k_train": {"dataset_id": "org/gsm8k"},
            },
            "gsm8k_split": {
                "source": "gsm8k_train",
                "dev": {"name": "gsm8k_dev"},
                "grpo_train": {"name": "gsm8k_grpo_train"},
            },
        }

        assert (
            resolve_dataset_cfg(config, split_name)
            is config["datasets"]["gsm8k_train"]
        )

    def test_unknown_split_raises(self) -> None:
        config = {
            "datasets": {"sft_train": {}},
            "gsm8k_split": {
                "source": "gsm8k_train",
                "dev": {"name": "gsm8k_dev"},
                "grpo_train": {"name": "gsm8k_grpo_train"},
            },
        }

        with pytest.raises(KeyError, match="Cannot resolve dataset config"):
            resolve_dataset_cfg(config, "missing")


class TestHashing:
    def test_sha256_bytes_known_vector(self) -> None:
        assert (
            sha256_bytes(b"")
            == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        )
        assert (
            sha256_bytes(b"abc")
            == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        )

    def test_sha256_text_matches_bytes_and_handles_unicode(self) -> None:
        text = "中文abc\n"

        assert sha256_text(text) == sha256_bytes(text.encode("utf-8"))

    def test_sha256_file_matches_bytes(self, tmp_path: Path) -> None:
        data = "你好, world\n".encode() * 100
        path = tmp_path / "payload.bin"
        path.write_bytes(data)

        assert sha256_file(path) == sha256_bytes(data)

    @pytest.mark.parametrize("chunk_size", [1, 3, 7, 1024])
    def test_sha256_file_chunking_does_not_change_digest(
        self, tmp_path: Path, chunk_size: int
    ) -> None:
        data = bytes(range(256)) * 5
        path = tmp_path / "payload.bin"
        path.write_bytes(data)

        assert sha256_file(path, chunk_size=chunk_size) == sha256_bytes(data)

    def test_sha256_file_accepts_str_path(self, tmp_path: Path) -> None:
        path = tmp_path / "payload.bin"
        path.write_bytes(b"abc")

        assert sha256_file(str(path)) == sha256_bytes(b"abc")

    def test_sha256_file_missing_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            sha256_file(tmp_path / "missing.bin")


class TestCanonicalJson:
    def test_sorts_keys_and_removes_whitespace(self) -> None:
        result = canonical_json({"b": 1, "a": {"z": 2, "y": [3, 4]}})

        assert result == '{"a":{"y":[3,4],"z":2},"b":1}'

    def test_preserves_unicode(self) -> None:
        result = canonical_json({"text": "中文"})

        assert result == '{"text":"中文"}'

    def test_is_deterministic_across_key_insertion_order(self) -> None:
        first = {"b": [1, 2], "a": {"d": 4, "c": 3}}
        second = {"a": {"c": 3, "d": 4}, "b": [1, 2]}

        assert canonical_json(first) == canonical_json(second)

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (None, "null"),
            (True, "true"),
            (False, "false"),
            (0, "0"),
            (1.5, "1.5"),
            ("x", '"x"'),
            ([], "[]"),
            ({}, "{}"),
        ],
    )
    def test_primitive_values(self, value: object, expected: str) -> None:
        assert canonical_json(value) == expected


class TestExtractRecordId:
    def test_column_string_id(self) -> None:
        rule = {"type": "column", "column": "id"}

        assert extract_record_id({"id": "abc-123"}, rule) == "abc-123"

    def test_column_without_cast_rejects_non_string(self) -> None:
        rule = {"type": "column", "column": "id"}

        with pytest.raises(TypeError, match="Invalid ID"):
            extract_record_id({"id": 123}, rule)

    @pytest.mark.parametrize("value", ["", None, b"bytes"])
    def test_column_rejects_invalid_values(self, value: object) -> None:
        rule = {"type": "column", "column": "id"}

        with pytest.raises(TypeError, match="Invalid ID"):
            extract_record_id({"id": value}, rule)

    def test_column_cast_str_accepts_int(self) -> None:
        rule = {"type": "column", "column": "key", "cast": "str"}

        assert extract_record_id({"key": 123}, rule) == "123"
        assert extract_record_id({"key": 0}, rule) == "0"

    @pytest.mark.parametrize("value", [True, False, 1.0, None, ""])
    def test_column_cast_str_rejects_non_int(self, value: object) -> None:
        rule = {"type": "column", "column": "key", "cast": "str"}

        with pytest.raises(TypeError, match="Invalid ID"):
            extract_record_id({"key": value}, rule)

    def test_sha256_id_hashes_utf8_text(self) -> None:
        question = "What is 2 + 2? 中文"
        rule = {"type": "sha256", "column": "question"}

        assert extract_record_id({"question": question}, rule) == sha256_text(question)

    @pytest.mark.parametrize("value", [123, None, b"bytes", ["x"]])
    def test_sha256_id_rejects_non_string(self, value: object) -> None:
        rule = {"type": "sha256", "column": "question"}

        with pytest.raises(TypeError, match="Expected string"):
            extract_record_id({"question": value}, rule)

    def test_missing_column_raises_key_error(self) -> None:
        rule = {"type": "column", "column": "id"}

        with pytest.raises(KeyError, match="ID column 'id' not found"):
            extract_record_id({"other": "x"}, rule)

    def test_missing_column_checked_before_rule_type(self) -> None:
        rule = {"type": "unknown", "column": "id"}

        with pytest.raises(KeyError, match="ID column 'id' not found"):
            extract_record_id({}, rule)

    def test_unsupported_rule_type_raises(self) -> None:
        rule = {"type": "unknown", "column": "id"}

        with pytest.raises(ValueError, match="Unsupported id_rule.type"):
            extract_record_id({"id": "x"}, rule)


class TestLoadHfRows:
    def test_loads_pinned_split_as_plain_dicts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import datasets

        calls: list[tuple[tuple, dict]] = []

        class FakeDataset:
            def __iter__(self):
                yield {"text": "a"}
                yield {"text": "b"}

        def fake_load_dataset(*args: object, **kwargs: object) -> FakeDataset:
            calls.append((args, kwargs))
            return FakeDataset()

        monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
        cfg = {
            "dataset_id": "org/data",
            "config": "main",
            "split": "test",
            "revision": "rev-1",
        }

        rows = load_hf_rows(cfg)

        assert rows == [{"text": "a"}, {"text": "b"}]
        assert all(type(row) is dict for row in rows)
        assert calls == [
            (("org/data", "main"), {"split": "test", "revision": "rev-1"})
        ]


class TestBuildRecords:
    def test_applies_transform_and_attaches_id(self) -> None:
        rows = [{"key": "a", "text": "one"}, {"key": "b", "text": "two"}]
        cfg = {
            "dataset_id": "org/data",
            "split": "train",
            "id_rule": {"type": "column", "column": "key"},
            "expected_num_examples": 2,
        }

        def transform(record: dict) -> dict:
            return {**record, "text": record["text"].upper()}

        records = build_records(rows, cfg, transform=transform)

        assert records == [
            {"id": "a", "key": "a", "text": "ONE"},
            {"id": "b", "key": "b", "text": "TWO"},
        ]

    def test_computes_id_from_transformed_record(self) -> None:
        rows = [{"question": "  What is 2+2?  ", "answer": "4"}]
        cfg = {
            "dataset_id": "org/data",
            "split": "train",
            "id_rule": {"type": "sha256", "column": "question"},
            "expected_num_examples": 1,
        }

        def transform(record: dict) -> dict:
            return {
                "question": record["question"].strip(),
                "answer": record["answer"],
            }

        records = build_records(rows, cfg, transform=transform)

        assert records == [
            {
                "id": sha256_text("What is 2+2?"),
                "question": "What is 2+2?",
                "answer": "4",
            }
        ]

    def test_detects_duplicates_introduced_by_transform(self) -> None:
        rows = [
            {"question": "  What is 2+2?  ", "answer": "4"},
            {"question": "What is 2+2?", "answer": "4"},
        ]
        cfg = {
            "dataset_id": "org/data",
            "split": "train",
            "id_rule": {"type": "sha256", "column": "question"},
        }

        def transform(record: dict) -> dict:
            return {
                "question": record["question"].strip(),
                "answer": record["answer"],
            }

        with pytest.raises(ValueError, match="Duplicate record ID"):
            build_records(rows, cfg, transform=transform)

    def test_skips_duplicate_after_transform_when_not_failing(self) -> None:
        rows = [{"key": "a", "value": 1}, {"key": "a", "value": 2}]
        cfg = {
            "dataset_id": "org/data",
            "split": "train",
            "id_rule": {"type": "column", "column": "key"},
        }
        transformed: list[str] = []

        def transform(record: dict) -> dict:
            transformed.append(record["key"])
            return record

        records = build_records(
            rows, cfg, transform=transform, fail_on_duplicate_id=False
        )

        assert records == [{"id": "a", "key": "a", "value": 1}]
        assert transformed == ["a", "a"]

    def test_rejects_duplicate_ids_by_default(self) -> None:
        rows = [{"key": "a"}, {"key": "a"}]
        cfg = {
            "dataset_id": "org/data",
            "split": "train",
            "id_rule": {"type": "column", "column": "key"},
        }

        with pytest.raises(ValueError, match="Duplicate record ID"):
            build_records(rows, cfg)


class TestWriteReadJsonl:
    def test_roundtrip_and_deterministic_format(self, tmp_path: Path) -> None:
        rows = [
            {"b": 2, "a": "first"},
            {"a": "第二行", "c": [1, 2, None]},
        ]
        path = tmp_path / "nested" / "rows.jsonl"

        digest = write_jsonl(path, rows)

        expected = "".join(canonical_json(row) + "\n" for row in rows)
        assert path.read_text(encoding="utf-8") == expected
        assert digest == sha256_file(path)
        assert read_jsonl(path) == rows

    def test_accepts_iterable_and_str_path(self, tmp_path: Path) -> None:
        path = tmp_path / "rows.jsonl"
        rows = ({"i": i} for i in range(3))

        digest = write_jsonl(str(path), rows)

        assert read_jsonl(str(path)) == [{"i": 0}, {"i": 1}, {"i": 2}]
        assert digest == sha256_file(path)

    def test_empty_rows(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.jsonl"

        digest = write_jsonl(path, [])

        assert path.read_bytes() == b""
        assert digest == sha256_bytes(b"")
        assert read_jsonl(path) == []

    def test_overwrites_existing_file(self, tmp_path: Path) -> None:
        path = tmp_path / "rows.jsonl"
        path.write_text('{"old": true}\n', encoding="utf-8")

        write_jsonl(path, [{"new": 1}])

        assert read_jsonl(path) == [{"new": 1}]

    def test_read_skips_blank_lines(self, tmp_path: Path) -> None:
        path = tmp_path / "rows.jsonl"
        path.write_text('\n{"a": 1}\n   \n\t\n{"b": 2}\n\n', encoding="utf-8")

        assert read_jsonl(path) == [{"a": 1}, {"b": 2}]

    def test_read_invalid_json_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "rows.jsonl"
        path.write_text('{"a": 1}\n{not-json}\n', encoding="utf-8")

        with pytest.raises(json.JSONDecodeError):
            read_jsonl(path)

    @pytest.mark.parametrize("line", ["[1, 2]\n", '"text"\n', "42\n", "null\n"])
    def test_read_non_object_raises_with_line_number(
        self, tmp_path: Path, line: str
    ) -> None:
        path = tmp_path / "rows.jsonl"
        path.write_text('{"ok": true}\n' + line, encoding="utf-8")

        with pytest.raises(ValueError, match="Expected JSON object") as exc_info:
            read_jsonl(path)
        assert f"{path}:2" in str(exc_info.value)

    def test_read_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            read_jsonl(tmp_path / "missing.jsonl")


class TestWriteJson:
    def test_writes_sorted_pretty_utf8_json(self, tmp_path: Path) -> None:
        path = tmp_path / "nested" / "result.json"
        data = {"b": [1, "中文"], "a": {"z": None, "y": True}}

        digest = write_json(path, data)

        expected = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        assert path.read_text(encoding="utf-8") == expected
        assert path.read_bytes().endswith(b"\n")
        assert digest == sha256_file(path)
        assert digest == sha256_bytes(expected.encode("utf-8"))
        assert json.loads(path.read_text(encoding="utf-8")) == data

    def test_accepts_str_path(self, tmp_path: Path) -> None:
        path = tmp_path / "result.json"

        digest = write_json(str(path), {"a": 1})

        assert digest == sha256_file(path)
        assert path.read_text(encoding="utf-8") == '{\n  "a": 1\n}\n'

    def test_serialization_is_deterministic(self, tmp_path: Path) -> None:
        first = tmp_path / "first.json"
        second = tmp_path / "second.json"

        first_digest = write_json(first, {"b": 2, "a": 1})
        second_digest = write_json(second, {"a": 1, "b": 2})

        assert first_digest == second_digest
        assert first.read_bytes() == second.read_bytes()


class TestWriteSplit:
    def test_writes_sorted_data_ids_and_metadata(self, tmp_path: Path) -> None:
        records = [
            {"id": "b", "text": "第二"},
            {"id": "a", "text": "first"},
        ]
        dataset_cfg = {
            "dataset_id": "openai/gsm8k",
            "config": "main",
            "revision": "rev-1",
            "split": "train",
        }
        prepared_dir = tmp_path / "prepared"
        manifests_dir = tmp_path / "manifests"

        metadata = write_split(
            "gsm8k_dev", records, dataset_cfg, prepared_dir, manifests_dir
        )

        data_path = prepared_dir / "gsm8k_dev.jsonl"
        ids_path = manifests_dir / "gsm8k_dev.ids.json"
        metadata_path = manifests_dir / "gsm8k_dev.metadata.json"

        assert read_jsonl(data_path) == [
            {"id": "a", "text": "first"},
            {"id": "b", "text": "第二"},
        ]
        assert json.loads(ids_path.read_text(encoding="utf-8")) == ["a", "b"]
        assert json.loads(metadata_path.read_text(encoding="utf-8")) == metadata
        assert metadata == {
            "schema_version": 1,
            "name": "gsm8k_dev",
            "dataset_id": "openai/gsm8k",
            "config": "main",
            "revision": "rev-1",
            "split": "train",
            "num_records": 2,
            "data_file": "gsm8k_dev.jsonl",
            "data_sha256": sha256_file(data_path),
            "ids_file": "gsm8k_dev.ids.json",
            "ids_sha256": sha256_file(ids_path),
        }

    def test_is_deterministic_across_directories(self, tmp_path: Path) -> None:
        records = [{"id": "x", "text": "中文"}, {"id": "a", "text": "ascii"}]
        dataset_cfg = {
            "dataset_id": "example/data",
            "revision": "rev-2",
            "split": "test",
        }

        first = write_split(
            "split", records, dataset_cfg, tmp_path / "p1", tmp_path / "m1"
        )
        second = write_split(
            "split", records, dataset_cfg, tmp_path / "p2", tmp_path / "m2"
        )

        assert first == second
        assert (tmp_path / "p1/split.jsonl").read_bytes() == (
            tmp_path / "p2/split.jsonl"
        ).read_bytes()
        assert (tmp_path / "m1/split.ids.json").read_bytes() == (
            tmp_path / "m2/split.ids.json"
        ).read_bytes()
        assert (tmp_path / "m1/split.metadata.json").read_bytes() == (
            tmp_path / "m2/split.metadata.json"
        ).read_bytes()
        assert "tmp_path" not in json.dumps(first)
        assert str(tmp_path) not in (tmp_path / "m1/split.metadata.json").read_text(
            encoding="utf-8"
        )

    def test_rejects_duplicate_ids(self, tmp_path: Path) -> None:
        records = [{"id": "a"}, {"id": "a"}]
        dataset_cfg = {
            "dataset_id": "example/data",
            "revision": "rev",
            "split": "train",
        }

        with pytest.raises(ValueError, match="Duplicate record ID"):
            write_split(
                "split",
                records,
                dataset_cfg,
                tmp_path / "prepared",
                tmp_path / "manifests",
            )

    def test_rejects_missing_id(self, tmp_path: Path) -> None:
        dataset_cfg = {
            "dataset_id": "example/data",
            "revision": "rev",
            "split": "train",
        }

        with pytest.raises(KeyError, match="missing required 'id'"):
            write_split(
                "split",
                [{"text": "no id"}],
                dataset_cfg,
                tmp_path / "prepared",
                tmp_path / "manifests",
            )
