import argparse
from pathlib import Path
from typing import Any

from sft_grpo_ablation.data.common import (
    load_data_config,
    resolve_dataset_cfg,
    resolve_paths,
    sha256_file,
    write_json,
    write_split,
)
from sft_grpo_ablation.data.eval_sets import prepare_eval_sets
from sft_grpo_ablation.data.gsm8k import prepare_gsm8k
from sft_grpo_ablation.data.leakage import check_and_remove_leakage
from sft_grpo_ablation.data.sft import prepare_sft, resolve_chat_template_path
from sft_grpo_ablation.data.special_tokens import (
    check_no_special_tokens,
    load_special_tokens,
)

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]


def _to_relative(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def run_prepare_data(config_path: Path, repo_root: Path) -> dict[str, Any]:
    config = load_data_config(config_path)
    config_sha256 = sha256_file(config_path)
    prepared_dir, manifests_dir = resolve_paths(config, repo_root)

    splits: dict[str, list[dict[str, Any]]] = {}
    splits.update(prepare_gsm8k(config))
    sft_splits, sft_filter_stats = prepare_sft(config, repo_root=repo_root)
    splits.update(sft_splits)
    splits.update(prepare_eval_sets(config))

    cleaned_splits, leakage_report = check_and_remove_leakage(splits, config)

    gsm8k_split_cfg = config["gsm8k_split"]
    special_tokens = load_special_tokens(config["datasets"]["sft_train"]["tokenizer"])
    for split_name in (
        "sft_train",
        gsm8k_split_cfg["dev"]["name"],
        gsm8k_split_cfg["grpo_train"]["name"],
    ):
        check_no_special_tokens(
            cleaned_splits[split_name],
            split_name=split_name,
            tokens=special_tokens,
        )

    report_path = repo_root / config["leakage_check"]["report_file"]
    leakage_report_sha256 = write_json(report_path, leakage_report)

    split_manifests: dict[str, dict[str, Any]] = {}
    for split_name in sorted(cleaned_splits):
        dataset_cfg = resolve_dataset_cfg(config, split_name)
        split_manifests[split_name] = write_split(
            split_name,
            cleaned_splits[split_name],
            dataset_cfg,
            prepared_dir,
            manifests_dir,
        )

    sft_cfg = config["datasets"]["sft_train"]
    template_path = resolve_chat_template_path(sft_cfg, repo_root=repo_root)
    tokenizer_cfg = sft_cfg["tokenizer"]
    sft_length_filter = {
        "chat_template_file": _to_relative(template_path, repo_root),
        "chat_template_sha256": sha256_file(template_path),
        "tokenizer_name": tokenizer_cfg["name"],
        "tokenizer_revision": tokenizer_cfg["revision"],
        "max_seq_len": sft_cfg["max_seq_len"],
    }

    manifest: dict[str, Any] = {
        "schema_version": config["schema_version"],
        "config_file": _to_relative(config_path, repo_root),
        "config_sha256": config_sha256,
        "sft_filter_stats": sft_filter_stats,
        "sft_length_filter": sft_length_filter,
        "leakage_report_file": _to_relative(report_path, repo_root),
        "leakage_report_sha256": leakage_report_sha256,
        "total_leakage_removed": leakage_report["total_removed"],
        "splits": split_manifests,
    }
    write_json(manifests_dir / "data_manifest.json", manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare pinned datasets, run leakage checks, and write manifests."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_REPO_ROOT / "configs" / "data.yaml",
        help="Path to configs/data.yaml",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Repository root used to resolve relative output paths.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = run_prepare_data(args.config, args.repo_root)
    print(f"config_sha256: {manifest['config_sha256']}")
    for split_name, meta in manifest["splits"].items():
        print(
            f"  {split_name}: {meta['num_records']} records (sha256={meta['data_sha256'][:12]}...)"
        )
    print(f"leakage_removed_total: {manifest['total_leakage_removed']}")


if __name__ == "__main__":
    main()
