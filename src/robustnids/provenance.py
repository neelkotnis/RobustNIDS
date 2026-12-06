"""Record and verify SHA-256 provenance manifests for raw dataset files.

Raw datasets are never modified after download. A manifest written immediately
after downloading pins the size and hash of every file, so that every later
pipeline stage can confirm it is reading exactly the files that were obtained
from the official source.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1
_CHUNK_SIZE = 1024 * 1024

# Files that operating systems create on their own; they are not dataset content.
_IGNORED_NAMES = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})


@dataclass(frozen=True)
class FileRecord:
    path: str  # POSIX-style path relative to the dataset directory
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class Manifest:
    dataset: str
    source_url: str
    downloaded_on: str  # ISO 8601 date
    files: tuple[FileRecord, ...]
    manifest_version: int = MANIFEST_VERSION


@dataclass(frozen=True)
class VerificationResult:
    missing: tuple[str, ...]
    modified: tuple[str, ...]
    unexpected: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not (self.missing or self.modified or self.unexpected)


def sha256_file(path: Path) -> str:
    """Hash a file in chunks so multi-gigabyte CSVs never load into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset_files(root: Path) -> dict[str, Path]:
    """Map POSIX relative paths to files, so manifests match across OSes."""
    files = (
        path
        for path in root.rglob("*")
        if path.is_file() and path.name not in _IGNORED_NAMES
    )
    return {path.relative_to(root).as_posix(): path for path in sorted(files)}


def record(root: Path, dataset: str, source_url: str, downloaded_on: date) -> Manifest:
    """Build a manifest describing every file under ``root``."""
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset directory not found: {root}")

    files = _dataset_files(root)
    if not files:
        raise ValueError(f"No files found under {root}")

    records = []
    for relative_path, path in files.items():
        size = path.stat().st_size
        logger.info("Hashing %s (%.1f MB)", relative_path, size / 1e6)
        records.append(FileRecord(relative_path, size, sha256_file(path)))

    return Manifest(
        dataset=dataset,
        source_url=source_url,
        downloaded_on=downloaded_on.isoformat(),
        files=tuple(records),
    )


def save(manifest: Manifest, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(manifest), indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def load(path: Path) -> Manifest:
    data = json.loads(path.read_text(encoding="utf-8"))
    version = data.get("manifest_version")
    if version != MANIFEST_VERSION:
        raise ValueError(
            f"Unsupported manifest version {version!r} in {path}; "
            f"expected {MANIFEST_VERSION}"
        )
    return Manifest(
        dataset=data["dataset"],
        source_url=data["source_url"],
        downloaded_on=data["downloaded_on"],
        files=tuple(FileRecord(**entry) for entry in data["files"]),
        manifest_version=version,
    )


def verify(manifest: Manifest, root: Path) -> VerificationResult:
    """Compare the files under ``root`` against a manifest.

    Extra files count as a failure: the raw directory must mirror the original
    download exactly, so that nothing derived is mistaken for source data.
    """
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset directory not found: {root}")

    expected = {entry.path: entry for entry in manifest.files}
    actual = _dataset_files(root)

    modified = []
    for relative_path in sorted(expected.keys() & actual.keys()):
        entry = expected[relative_path]
        path = actual[relative_path]
        logger.info("Checking %s", relative_path)
        if path.stat().st_size != entry.size_bytes or sha256_file(path) != entry.sha256:
            modified.append(relative_path)

    return VerificationResult(
        missing=tuple(sorted(expected.keys() - actual.keys())),
        modified=tuple(modified),
        unexpected=tuple(sorted(actual.keys() - expected.keys())),
    )
