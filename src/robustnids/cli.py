"""Command-line entry point: ``python -m robustnids <command>``."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from robustnids import __version__, provenance

logger = logging.getLogger("robustnids")

EXIT_OK = 0
EXIT_VERIFICATION_FAILED = 1
EXIT_ERROR = 2

DEFAULT_MANIFEST_DIR = Path("data/manifests")


def _record(args: argparse.Namespace) -> int:
    output = args.output or DEFAULT_MANIFEST_DIR / f"{args.dataset}.json"
    if output.exists() and not args.force:
        logger.error(
            "%s already exists. Re-recording would hide changes to the raw "
            "files; run 'verify' instead, or pass --force if the download "
            "was deliberately replaced.",
            output,
        )
        return EXIT_ERROR

    manifest = provenance.record(
        args.dataset_dir, args.dataset, args.source_url, args.downloaded_on
    )
    provenance.save(manifest, output)
    logger.info("Recorded %d file(s) in %s", len(manifest.files), output)
    return EXIT_OK


def _verify(args: argparse.Namespace) -> int:
    manifest = provenance.load(args.manifest)
    result = provenance.verify(manifest, args.dataset_dir)
    if result.ok:
        logger.info("All %d file(s) match %s", len(manifest.files), args.manifest)
        return EXIT_OK

    for label, paths in (
        ("Missing", result.missing),
        ("Modified", result.modified),
        ("Unexpected", result.unexpected),
    ):
        for path in paths:
            logger.error("%s: %s", label, path)
    return EXIT_VERIFICATION_FAILED


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="robustnids")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    prov = commands.add_parser(
        "provenance", help="record or verify hashes of raw dataset files"
    )
    prov_commands = prov.add_subparsers(dest="action", required=True)

    rec = prov_commands.add_parser("record", help="write a manifest for a dataset")
    rec.add_argument("dataset_dir", type=Path)
    rec.add_argument("--dataset", required=True, help="short name, e.g. cicids2017")
    rec.add_argument("--source-url", required=True)
    rec.add_argument(
        "--downloaded-on",
        type=date.fromisoformat,
        default=date.today(),
        help="download date as YYYY-MM-DD (default: today)",
    )
    rec.add_argument(
        "--output",
        type=Path,
        help="manifest path (default: data/manifests/<dataset>.json)",
    )
    rec.add_argument(
        "--force", action="store_true", help="overwrite an existing manifest"
    )
    rec.set_defaults(handler=_record)

    ver = prov_commands.add_parser("verify", help="check files against a manifest")
    ver.add_argument("dataset_dir", type=Path)
    ver.add_argument("--manifest", type=Path, required=True)
    ver.set_defaults(handler=_verify)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (OSError, ValueError) as error:
        logger.error("%s", error)
        return EXIT_ERROR
