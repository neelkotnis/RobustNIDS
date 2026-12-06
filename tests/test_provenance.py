from datetime import date
from pathlib import Path

import pytest

from robustnids import provenance

DOWNLOADED_ON = date(2026, 12, 7)


@pytest.fixture
def dataset_dir(tmp_path: Path) -> Path:
    root = tmp_path / "raw"
    (root / "nested").mkdir(parents=True)
    (root / "a.csv").write_bytes(b"col\n1\n")
    (root / "nested" / "b.csv").write_bytes(b"col\n2\n")
    return root


def _record(root: Path) -> provenance.Manifest:
    return provenance.record(root, "toy", "https://example.org/toy", DOWNLOADED_ON)


def test_sha256_matches_published_test_vector(tmp_path: Path) -> None:
    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")
    # FIPS 180-2 test vector for the message "abc".
    assert provenance.sha256_file(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_record_lists_files_sorted_with_posix_paths(dataset_dir: Path) -> None:
    manifest = _record(dataset_dir)

    assert [entry.path for entry in manifest.files] == ["a.csv", "nested/b.csv"]
    assert manifest.files[0].size_bytes == 6
    assert manifest.downloaded_on == "2026-12-07"


def test_record_ignores_operating_system_metadata(dataset_dir: Path) -> None:
    (dataset_dir / ".DS_Store").write_bytes(b"finder")
    (dataset_dir / "Thumbs.db").write_bytes(b"explorer")

    paths = [entry.path for entry in _record(dataset_dir).files]

    assert paths == ["a.csv", "nested/b.csv"]


def test_record_rejects_missing_and_empty_directories(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        _record(tmp_path / "absent")

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="No files"):
        _record(empty)


def test_manifest_survives_save_and_load(dataset_dir: Path, tmp_path: Path) -> None:
    manifest = _record(dataset_dir)
    path = tmp_path / "manifests" / "toy.json"

    provenance.save(manifest, path)

    assert provenance.load(path) == manifest


def test_load_rejects_unknown_manifest_version(tmp_path: Path) -> None:
    path = tmp_path / "old.json"
    path.write_text('{"manifest_version": 99}', encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported manifest version"):
        provenance.load(path)


def test_verify_passes_for_untouched_files(dataset_dir: Path) -> None:
    manifest = _record(dataset_dir)

    assert provenance.verify(manifest, dataset_dir).ok


def test_verify_detects_same_size_modification(dataset_dir: Path) -> None:
    manifest = _record(dataset_dir)
    # Same length as the original content, so only the hash can catch it.
    (dataset_dir / "a.csv").write_bytes(b"col\n9\n")

    result = provenance.verify(manifest, dataset_dir)

    assert result.modified == ("a.csv",)
    assert not result.ok


def test_verify_detects_missing_and_unexpected_files(dataset_dir: Path) -> None:
    manifest = _record(dataset_dir)
    (dataset_dir / "nested" / "b.csv").unlink()
    (dataset_dir / "derived.parquet").write_bytes(b"not source data")

    result = provenance.verify(manifest, dataset_dir)

    assert result.missing == ("nested/b.csv",)
    assert result.unexpected == ("derived.parquet",)
    assert result.modified == ()


def test_manifest_is_written_with_unix_line_endings(
    dataset_dir: Path, tmp_path: Path
) -> None:
    path = tmp_path / "toy.json"

    provenance.save(_record(dataset_dir), path)

    assert b"\r\n" not in path.read_bytes()
