from pathlib import Path

import pytest

from robustnids.cli import EXIT_ERROR, EXIT_OK, EXIT_VERIFICATION_FAILED, main


@pytest.fixture
def dataset_dir(tmp_path: Path) -> Path:
    root = tmp_path / "raw"
    root.mkdir()
    (root / "flows.csv").write_bytes(b"duration,label\n10,BENIGN\n")
    return root


def _record_args(dataset_dir: Path, manifest: Path) -> list[str]:
    return [
        "provenance",
        "record",
        str(dataset_dir),
        "--dataset",
        "toy",
        "--source-url",
        "https://example.org/toy",
        "--downloaded-on",
        "2026-12-07",
        "--output",
        str(manifest),
    ]


def test_record_then_verify_succeeds(dataset_dir: Path, tmp_path: Path) -> None:
    manifest = tmp_path / "toy.json"

    assert main(_record_args(dataset_dir, manifest)) == EXIT_OK
    verify_args = ["provenance", "verify", str(dataset_dir), "--manifest"]
    assert main([*verify_args, str(manifest)]) == EXIT_OK


def test_verify_fails_after_raw_file_changes(dataset_dir: Path, tmp_path: Path) -> None:
    manifest = tmp_path / "toy.json"
    main(_record_args(dataset_dir, manifest))
    (dataset_dir / "flows.csv").write_bytes(b"duration,label\n10,ATTACK\n")

    verify_args = ["provenance", "verify", str(dataset_dir), "--manifest"]
    assert main([*verify_args, str(manifest)]) == EXIT_VERIFICATION_FAILED


def test_record_refuses_to_overwrite_without_force(
    dataset_dir: Path, tmp_path: Path
) -> None:
    manifest = tmp_path / "toy.json"
    main(_record_args(dataset_dir, manifest))
    original = manifest.read_text(encoding="utf-8")

    assert main(_record_args(dataset_dir, manifest)) == EXIT_ERROR
    assert manifest.read_text(encoding="utf-8") == original
    assert main([*_record_args(dataset_dir, manifest), "--force"]) == EXIT_OK


def test_missing_dataset_directory_is_reported_not_raised(tmp_path: Path) -> None:
    args = _record_args(tmp_path / "absent", tmp_path / "toy.json")

    assert main(args) == EXIT_ERROR
