"""Command-line entry point: ``python -m robustnids <command>``."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import subprocess
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pandas as pd

from robustnids import __version__, provenance, splits
from robustnids.adversarial import assumptions, attack, comparison, defences
from robustnids.data import audit, ingest, labels, unsw_audit, unsw_nb15
from robustnids.data.cicids2017 import DATASET_NAME
from robustnids.experiments import config as experiment_config
from robustnids.experiments import reproduce, runner
from robustnids.features.preprocess import feature_columns
from robustnids.serving import build as model_build
from robustnids.serving import detector, samples

logger = logging.getLogger("robustnids")

EXIT_OK = 0
EXIT_VERIFICATION_FAILED = 1
EXIT_ERROR = 2

DEFAULT_MANIFEST_DIR = Path("data/manifests")
DEFAULT_PROCESSED_DIR = Path("data/processed") / DATASET_NAME
DEFAULT_EXPERIMENTS_DIR = Path("reports/experiments")
DEFAULT_ASSUMPTIONS_DIR = Path("reports/adversarial/assumptions") / DATASET_NAME
DEFAULT_MODELS_DIR = Path("models")
DEFAULT_SAMPLES_DIR = Path("data/samples")
DEFAULT_SERVING_CONFIG = Path("configs/serving/random_forest_augmented.toml")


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


DATASETS: tuple[str, ...] = (DATASET_NAME, unsw_nb15.DATASET_NAME)


def _dataset_paths(args: argparse.Namespace) -> None:
    """Fill in the directories a data command leaves unset, per dataset."""
    defaults = {
        "raw_dir": Path("data/raw") / args.dataset,
        "manifest": DEFAULT_MANIFEST_DIR / f"{args.dataset}.json",
        "out_dir": Path("data/processed") / args.dataset,
        "processed_dir": Path("data/processed") / args.dataset,
        "report_dir": Path("reports/data_audit") / args.dataset,
    }
    for name, default in defaults.items():
        if getattr(args, name, default) is None:
            setattr(args, name, default)


def _ingest(args: argparse.Namespace) -> int:
    _dataset_paths(args)
    if args.dataset == unsw_nb15.DATASET_NAME:
        summary = unsw_nb15.ingest(args.raw_dir, args.manifest, args.out_dir)
        for item in summary["files"]:
            logger.info(
                "%s: %d records, start times %s to %s",
                item["file"],
                item["rows"],
                item["first_stime"],
                item["last_stime"],
            )
        for column, problem in summary["conversion_problems"].items():
            logger.info(
                "%s: %d blank, %d unparseable",
                column,
                problem["blank"],
                problem["unparseable"],
            )
        return EXIT_OK
    summaries = ingest.ingest(args.raw_dir, args.manifest, args.out_dir)
    for item in summaries:
        logger.info(
            "%s: %d rows, %s to %s, %d outside capture date",
            item.day,
            item.rows,
            item.first_timestamp,
            item.last_timestamp,
            item.rows_outside_capture_date,
        )
    return EXIT_OK


def _audit(args: argparse.Namespace) -> int:
    _dataset_paths(args)
    if args.dataset == unsw_nb15.DATASET_NAME:
        summary_path = args.processed_dir / unsw_nb15.SUMMARY_FILENAME
        ingest_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        frame = unsw_nb15.load_processed(args.processed_dir)
        logger.info("Loaded %d records", len(frame))
        unsw_audit.write_report(
            unsw_audit.run_audit(frame), ingest_summary, args.report_dir
        )
        logger.info("Wrote %s", args.report_dir / "report.md")
        return EXIT_OK
    summary_path = args.processed_dir / ingest.SUMMARY_FILENAME
    ingest_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    frame = ingest.load_processed(args.processed_dir)
    logger.info("Loaded %d flows", len(frame))
    report = audit.run_audit(frame, seed=args.seed)
    audit.write_report(report, ingest_summary, args.report_dir)
    logger.info("Wrote %s", args.report_dir / "report.md")
    return EXIT_OK


def _load_labelled(dataset: str, processed_dir: Path) -> tuple[pd.DataFrame, str]:
    """The processed records with their targets, and the source fingerprint."""
    summary_path = processed_dir / ingest.SUMMARY_FILENAME
    source_sha256 = json.loads(summary_path.read_text(encoding="utf-8"))[
        "source_sha256"
    ]
    if dataset == unsw_nb15.DATASET_NAME:
        frame = unsw_nb15.add_targets(unsw_nb15.load_processed(processed_dir))
    else:
        frame = labels.add_targets(ingest.load_processed(processed_dir))
    return frame, source_sha256


def _make_splits(args: argparse.Namespace) -> int:
    args.processed_dir = args.processed_dir or Path("data/processed") / args.dataset
    args.out_dir = args.out_dir or Path("data/splits") / args.dataset
    args.report_dir = args.report_dir or Path("reports/splits") / args.dataset
    unsw = args.dataset == unsw_nb15.DATASET_NAME
    build = splits.build_all_unsw if unsw else splits.build_all
    descriptions = (
        splits.UNSW_REGIME_DESCRIPTIONS if unsw else splits.REGIME_DESCRIPTIONS
    )

    frame, source_sha256 = _load_labelled(args.dataset, args.processed_dir)
    feature_hashes = None
    args.report_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        built, feature_hashes = build(frame, seed, args.block_minutes, feature_hashes)
        out_dir = splits.seed_dir(args.out_dir, seed)
        entries = []
        for split in built:
            seen = splits.seen_in_train(split.partition, feature_hashes)
            splits.save(split, frame, seen, out_dir, source_sha256)
            counts, stats = splits.summarise(split, frame, seen)
            entries.append((split, counts, stats))
        report = args.report_dir / f"seed{seed}.md"
        report.write_text(
            splits.render_summary(entries, source_sha256, descriptions),
            encoding="utf-8",
            newline="\n",
        )
        logger.info(
            "Seed %d: wrote %d splits to %s and %s", seed, len(built), out_dir, report
        )
    return EXIT_OK


def _run_experiment(args: argparse.Namespace, **analysis: object) -> int:
    """Run a configured experiment, with its defence if it names one.

    ``analysis`` may replace the run and the summary, as the attacks do. The
    data and splits default to those of the configuration's dataset.
    """
    analysis.setdefault("run", defences.run)
    config = experiment_config.load_config(args.config)
    if args.seeds:
        unknown = sorted(set(args.seeds) - set(config.seeds))
        if unknown:
            raise ValueError(
                f"Seeds {unknown} are not in {config.id}'s seeds {list(config.seeds)}"
            )
        config = dataclasses.replace(config, seeds=tuple(args.seeds))
    processed_dir = args.processed_dir or Path("data/processed") / config.dataset
    splits_dir = args.splits_dir or Path("data/splits") / config.dataset
    frame, source_sha256 = _load_labelled(config.dataset, processed_dir)

    def load_split(name: str, seed: int) -> splits.LoadedSplit:
        directory = splits.seed_dir(splits_dir, seed)
        return splits.load(directory, name, frame, source_sha256)

    out_dir = args.out_dir / config.id
    runner.run_experiment(
        config, frame, load_split, source_sha256, out_dir, args.resume, **analysis
    )
    logger.info("Wrote %s", out_dir / "summary.md")
    return EXIT_OK


def _run_attack(args: argparse.Namespace) -> int:
    if experiment_config.load_config(args.config).dataset != DATASET_NAME:
        raise ValueError(
            "The evasion attack is defined for CIC-IDS2017 only (decision 0009)"
        )
    return _run_experiment(args, run=defences.run_attack, render=attack.render_summary)


def _compare_runs(args: argparse.Namespace) -> int:
    comparisons = reproduce.compare_dirs(args.reference_dir, args.rerun_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        reproduce.render_report(comparisons), encoding="utf-8", newline="\n"
    )
    reproduced = sum(c.reproduced for c in comparisons)
    logger.info(
        "%d of %d rerun records reproduce the committed ones; wrote %s",
        reproduced,
        len(comparisons),
        args.output,
    )
    return EXIT_OK if reproduced == len(comparisons) else EXIT_VERIFICATION_FAILED


def _figures(args: argparse.Namespace) -> int:
    try:
        from robustnids import figures
    except ImportError as error:  # pragma: no cover - only without the extra
        raise ValueError(f"{error}. Install the figures extra (uv sync)") from None
    for path in figures.write_all(args.reports_dir, args.configs_dir, args.out_dir):
        logger.info("Wrote %s", path)
    return EXIT_OK


def _check_assumptions(args: argparse.Namespace) -> int:
    summary_path = args.processed_dir / ingest.SUMMARY_FILENAME
    source_sha256 = json.loads(summary_path.read_text(encoding="utf-8"))[
        "source_sha256"
    ]
    frame = labels.add_targets(ingest.load_processed(args.processed_dir))
    logger.info("Loaded %d flows", len(frame))
    report = assumptions.run_checks(frame)
    assumptions.write_report(report, source_sha256, args.report_dir)
    logger.info("Wrote %s", args.report_dir / "report.md")
    return EXIT_OK


def _compare_defences(args: argparse.Namespace) -> int:
    output = comparison.write_comparison(args.reports_dir, args.output)
    logger.info("Wrote %s", output)
    return EXIT_OK


def _build_model(args: argparse.Namespace) -> int:
    serving = model_build.load_serving_config(args.config)
    experiment = model_build.load_experiment(serving)
    env = runner.environment()
    if env["git"]["dirty"] is not False:
        raise ValueError(
            "Model files are built only from a clean commit; commit or stash the "
            f"changes first (git state: {env['git']})"
        )
    reference_file = model_build.reference_path(
        args.reports_dir, experiment.id, serving
    )
    reference = json.loads(reference_file.read_text(encoding="utf-8"))
    processed_dir = args.processed_dir or Path("data/processed") / experiment.dataset
    splits_dir = args.splits_dir or Path("data/splits") / experiment.dataset
    frame, source_sha256 = _load_labelled(experiment.dataset, processed_dir)
    split = splits.load(
        splits.seed_dir(splits_dir, serving.seed), serving.split, frame, source_sha256
    )
    logger.info(
        "Training %s (%s, %s, seed %d)",
        serving.name,
        experiment.id,
        serving.model,
        serving.seed,
    )
    model, card = model_build.build(
        serving, experiment, frame, split, source_sha256, reference, reference_file, env
    )
    logger.info("Training reproduced %s", reference_file)
    out_dir = args.out_dir / serving.name
    card = model_build.save_verified(
        model, card, out_dir, serving, frame, split, reference
    )
    logger.info("The saved model scores the test partition as recorded")
    logger.info(
        "Wrote %s (%.1f MB, SHA-256 %s)",
        out_dir / detector.MODEL_FILENAME,
        card["file"]["size_bytes"] / 1e6,
        card["file"]["sha256"],
    )
    return EXIT_OK


def _sample(args: argparse.Namespace) -> int:
    serving = model_build.load_serving_config(args.config)
    experiment = model_build.load_experiment(serving)
    processed_dir = args.processed_dir or Path("data/processed") / experiment.dataset
    splits_dir = args.splits_dir or Path("data/splits") / experiment.dataset
    frame, source_sha256 = _load_labelled(experiment.dataset, processed_dir)
    split = splits.load(
        splits.seed_dir(splits_dir, serving.seed), serving.split, frame, source_sha256
    )
    sample = samples.draw_sample(
        frame,
        split,
        list(feature_columns(experiment.feature_set)),
        benign=args.benign,
        per_family=args.per_family,
    )
    output = args.output or DEFAULT_SAMPLES_DIR / f"{serving.name}-test.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output, index=False, encoding="utf-8", lineterminator="\n")
    counts = sample["family"].value_counts()
    logger.info(
        "Wrote %d test flows (%s) to %s",
        len(sample),
        ", ".join(f"{family} {count}" for family, count in counts.items()),
        output,
    )
    return EXIT_OK


def _dashboard(args: argparse.Namespace) -> int:
    for directory in (args.reports_dir, args.configs_dir):
        if not directory.is_dir():
            raise ValueError(
                f"{directory} not found; run the dashboard from the repository's "
                "top folder, or pass --reports-dir and --configs-dir"
            )
    script = Path(__file__).parent / "serving" / "dashboard.py"
    environment = {
        **os.environ,
        "ROBUSTNIDS_SERVICE_URL": args.service_url,
        "ROBUSTNIDS_SAMPLE": str(args.sample),
        "ROBUSTNIDS_REPORTS_DIR": str(args.reports_dir),
        "ROBUSTNIDS_CONFIGS_DIR": str(args.configs_dir),
    }
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(script),
        "--server.address",
        "127.0.0.1",
        "--server.port",
        str(args.port),
        "--browser.gatherUsageStats",
        "false",
        "--client.toolbarMode",
        "minimal",
        # No first-run prompt for an email address, and no browser opened.
        "--server.headless",
        "true",
    ]
    logger.info("Dashboard on http://127.0.0.1:%d (Ctrl+C to stop)", args.port)
    return subprocess.run(command, env=environment, check=False).returncode


def _check_model(args: argparse.Namespace) -> int:
    try:
        card = detector.read_card(args.model_dir)
    except detector.ModelFileError as error:
        logger.error("%s", error)
        return EXIT_VERIFICATION_FAILED
    built, training = card["built"], card["training"]
    logger.info("%s: the model file matches its card", card["name"])
    logger.info(
        "Built from commit %s%s; reproduces %s",
        built["commit"],
        " (uncommitted changes)" if built["dirty"] else "",
        card["reference"]["record"],
    )
    logger.info(
        "Trained on %s (%s, seed %d)",
        training["dataset"],
        training["experiment"],
        training["seed"],
    )
    mismatches = detector.library_mismatches(card)
    if mismatches:
        logger.error("Installed libraries differ: %s", "; ".join(mismatches))
        return EXIT_VERIFICATION_FAILED
    logger.info("Installed libraries match the build")
    return EXIT_OK


def _serve(args: argparse.Namespace) -> int:
    # Imported here so the research pipeline runs without the serve extra.
    try:
        import uvicorn

        from robustnids.serving import api
    except ImportError as error:
        raise ValueError(
            f"{error}. Install the service's dependencies with "
            "'uv sync' (or pip install 'robustnids[serve]')"
        ) from None
    loaded = detector.load(args.model_dir)
    logger.info(
        "Serving %s (commit %s) on http://%s:%d; API documentation at /docs",
        loaded.card["name"],
        loaded.card["built"]["commit"],
        args.host,
        args.port,
    )
    uvicorn.run(api.create_app(loaded), host=args.host, port=args.port)
    return EXIT_OK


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

    data = commands.add_parser("data", help="ingest and audit a dataset")
    data_commands = data.add_subparsers(dest="action", required=True)
    dataset_help = "which dataset (directories default to data/*/DATASET)"

    ing = data_commands.add_parser(
        "ingest", help="verify provenance, then convert raw CSVs to Parquet"
    )
    ing.add_argument(
        "--dataset", choices=DATASETS, default=DATASET_NAME, help=dataset_help
    )
    ing.add_argument("--raw-dir", type=Path)
    ing.add_argument("--manifest", type=Path)
    ing.add_argument("--out-dir", type=Path)
    ing.set_defaults(handler=_ingest)

    aud = data_commands.add_parser("audit", help="write the data quality report")
    aud.add_argument(
        "--dataset", choices=DATASETS, default=DATASET_NAME, help=dataset_help
    )
    aud.add_argument("--processed-dir", type=Path)
    aud.add_argument("--report-dir", type=Path)
    aud.add_argument("--seed", type=int, default=42)
    aud.set_defaults(handler=_audit)

    split_parser = commands.add_parser("splits", help="build evaluation splits")
    split_commands = split_parser.add_subparsers(dest="action", required=True)
    make = split_commands.add_parser(
        "make", help="build and save every split regime with its summary"
    )
    make.add_argument(
        "--dataset", choices=DATASETS, default=DATASET_NAME, help=dataset_help
    )
    make.add_argument("--processed-dir", type=Path)
    make.add_argument("--out-dir", type=Path)
    make.add_argument("--report-dir", type=Path)
    make.add_argument(
        "--seeds", type=int, nargs="+", default=[42], help="one split per seed"
    )
    make.add_argument("--block-minutes", type=int, default=splits.DEFAULT_BLOCK_MINUTES)
    make.set_defaults(handler=_make_splits)

    experiment = commands.add_parser("experiment", help="run configured experiments")
    experiment_commands = experiment.add_subparsers(dest="action", required=True)
    run = experiment_commands.add_parser("run", help="run one experiment config")
    run.add_argument("config", type=Path)
    run.add_argument("--processed-dir", type=Path)
    run.add_argument("--splits-dir", type=Path)
    run.add_argument("--out-dir", type=Path, default=DEFAULT_EXPERIMENTS_DIR)
    run.add_argument(
        "--resume",
        action="store_true",
        help="reuse runs already recorded by the same clean commit",
    )
    run.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="run only these of the configuration's seeds",
    )
    run.set_defaults(handler=_run_experiment)

    compare_runs = experiment_commands.add_parser(
        "compare",
        help="compare rerun records with the committed ones (docs/REPRODUCIBILITY.md)",
    )
    compare_runs.add_argument(
        "rerun_dir", type=Path, help="experiments folder of the rerun"
    )
    compare_runs.add_argument(
        "--reference-dir", type=Path, default=DEFAULT_EXPERIMENTS_DIR
    )
    compare_runs.add_argument(
        "--output", type=Path, default=Path("reports/reproduction/report.md")
    )
    compare_runs.set_defaults(handler=_compare_runs)

    adversarial = commands.add_parser(
        "adversarial", help="constrained evasion attacks (docs/THREAT_MODEL.md)"
    )
    adversarial_commands = adversarial.add_subparsers(dest="action", required=True)
    check = adversarial_commands.add_parser(
        "check-assumptions",
        help="measure the threat model's assumptions about the flow exporter",
    )
    check.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    check.add_argument("--report-dir", type=Path, default=DEFAULT_ASSUMPTIONS_DIR)
    check.set_defaults(handler=_check_assumptions)

    run_attack = adversarial_commands.add_parser(
        "attack",
        help="train each model, then attack its test attacks within the budget grid",
    )
    run_attack.add_argument("config", type=Path)
    run_attack.add_argument("--processed-dir", type=Path)
    run_attack.add_argument("--splits-dir", type=Path)
    run_attack.add_argument("--out-dir", type=Path, default=DEFAULT_EXPERIMENTS_DIR)
    run_attack.add_argument(
        "--resume",
        action="store_true",
        help="reuse runs already recorded by the same clean commit",
    )
    run_attack.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="run only these of the configuration's seeds",
    )
    run_attack.set_defaults(handler=_run_attack)

    compare = adversarial_commands.add_parser(
        "compare-defences",
        help="tabulate the E05 and E06 results of every defence on every axis",
    )
    compare.add_argument("--reports-dir", type=Path, default=DEFAULT_EXPERIMENTS_DIR)
    compare.add_argument(
        "--output", type=Path, default=DEFAULT_EXPERIMENTS_DIR / "defences.md"
    )
    compare.set_defaults(handler=_compare_defences)

    model = commands.add_parser("model", help="build and check the served model")
    model_commands = model.add_subparsers(dest="action", required=True)
    build = model_commands.add_parser(
        "build",
        help="retrain a recorded run, verify it against its record, and save it",
    )
    build.add_argument("config", type=Path, help="serving configuration (TOML)")
    build.add_argument("--processed-dir", type=Path)
    build.add_argument("--splits-dir", type=Path)
    build.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_EXPERIMENTS_DIR,
        help="where the experiments' run records are",
    )
    build.add_argument("--out-dir", type=Path, default=DEFAULT_MODELS_DIR)
    build.set_defaults(handler=_build_model)

    check_model = model_commands.add_parser(
        "check", help="check a model directory's file hash and library versions"
    )
    check_model.add_argument("model_dir", type=Path)
    check_model.set_defaults(handler=_check_model)

    sample = model_commands.add_parser(
        "sample",
        help="write labelled test flows of the served model's split to a CSV file",
    )
    sample.add_argument("config", type=Path, nargs="?", default=DEFAULT_SERVING_CONFIG)
    sample.add_argument("--processed-dir", type=Path)
    sample.add_argument("--splits-dir", type=Path)
    sample.add_argument(
        "--output",
        type=Path,
        help="CSV path (default: data/samples/<model>-test.csv)",
    )
    sample.add_argument("--benign", type=int, default=2_000)
    sample.add_argument("--per-family", type=int, default=200)
    sample.set_defaults(handler=_sample)

    serve = commands.add_parser(
        "serve", help="run the inference service for a built model (local use)"
    )
    serve.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR / "random-forest-augmented",
    )
    serve.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to listen on (default: this computer only)",
    )
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(handler=_serve)

    figures_parser = commands.add_parser(
        "figures", help="draw the README and report figures from the run records"
    )
    figures_parser.add_argument(
        "--reports-dir", type=Path, default=DEFAULT_EXPERIMENTS_DIR
    )
    figures_parser.add_argument(
        "--configs-dir", type=Path, default=Path("configs/experiments")
    )
    figures_parser.add_argument("--out-dir", type=Path, default=Path("docs/images"))
    figures_parser.set_defaults(handler=_figures)

    dashboard = commands.add_parser(
        "dashboard", help="run the dashboard (results, scoring and evasion)"
    )
    dashboard.add_argument("--service-url", default="http://127.0.0.1:8000")
    dashboard.add_argument(
        "--sample",
        type=Path,
        default=DEFAULT_SAMPLES_DIR / "random-forest-augmented-test.csv",
    )
    dashboard.add_argument("--reports-dir", type=Path, default=DEFAULT_EXPERIMENTS_DIR)
    dashboard.add_argument(
        "--configs-dir", type=Path, default=Path("configs/experiments")
    )
    dashboard.add_argument("--port", type=int, default=8501)
    dashboard.set_defaults(handler=_dashboard)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (OSError, ValueError, model_build.ReproductionError) as error:
        logger.error("%s", error)
        return EXIT_ERROR
