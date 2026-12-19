from pathlib import Path

import pytest

from robustnids import cli, figures
from robustnids.serving import results

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "experiments"
CONFIGS = ROOT / "configs" / "experiments"


@pytest.fixture(scope="module")
def data():
    return figures.headline_data(REPORTS, CONFIGS)


def test_headline_data_comes_from_the_run_records(data) -> None:
    runs = results.runs(REPORTS, CONFIGS)
    protocols = results.by_split(runs, "E02").set_index(["split", "model"])
    value = data.set_index(["question", "model"])["recall"]
    assert (
        value["benchmark", "logreg"]
        == protocols.loc[("time_block", "logreg"), "recall"]
    )
    assert (
        value["later", "xgboost"] == protocols.loc[("day_forward", "xgboost"), "recall"]
    )
    held_out = results.by_held_out_family(runs, "E03")
    expected = held_out[held_out["model"] == "random_forest"]["recall"].mean()
    assert value["unseen", "random_forest"] == pytest.approx(expected)
    grid = results.robust_recall(REPORTS, "E04", "logreg")
    assert value["evasion", "logreg"] == grid["recall"].iloc[-1]
    assert len(data) == len(figures.MODELS) * len(figures.QUESTIONS)


def test_figures_command_writes_the_headline_figure(tmp_path: Path) -> None:
    assert cli.main(["figures", "--out-dir", str(tmp_path)]) == cli.EXIT_OK
    image = (tmp_path / "headline.png").read_bytes()
    assert image.startswith(b"\x89PNG")
    assert len(image) > 20_000
