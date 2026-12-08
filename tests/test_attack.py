from pathlib import Path

import numpy as np
import pytest

from conftest import flow_from_packets, flows_frame
from robustnids.adversarial import attack, defences, perturb
from robustnids.data import cicids2017 as schema
from robustnids.experiments import config as experiment_config

NAN = np.nan
COLUMNS = list(schema.FLOW_FEATURE_COLUMNS)


class DurationModel:
    """Flags flows shorter than a cut-off: dilation is the way to evade it."""

    def __init__(self, cutoff_us: float) -> None:
        self.cutoff_us = cutoff_us

    def predict_proba(self, features):
        score = (features["flow_duration"].to_numpy() < self.cutoff_us).astype(float)
        return np.column_stack([1 - score, score])


def _grid(*cells: tuple[int, int, float], original: float) -> np.ndarray:
    """One flow's scores: NaN everywhere except the original and given cells."""
    scores = np.full((1, len(attack.DILATIONS), len(attack.PADDINGS)), NAN)
    scores[0, 0, 0] = original
    for i, j, value in cells:
        scores[0, i, j] = value
    return scores


def test_budget_minimum_takes_the_lowest_score_within_each_budget() -> None:
    scores = _grid((2, 0, 0.4), (0, 3, 0.2), original=0.9)
    lowest = attack.budget_minimum(scores)[0]

    assert lowest[0, 0] == 0.9  # no attack
    assert lowest[1, 0] == 0.9  # dilation 1.1 not allowed: original score stays
    assert lowest[2, 0] == 0.4  # dilation 1.25 allowed
    assert lowest[0, 3] == 0.2  # padding 32 bytes allowed
    assert lowest[-1, -1] == 0.2  # full budget reaches the best pair


def test_summary_reports_robust_recall_cheapest_pair_and_campaign() -> None:
    evades_by_padding = _grid((0, 4, 0.1), original=0.9)
    evades_by_dilation = _grid((4, 0, 0.1), original=0.9)
    out_of_reach = _grid(original=0.9)
    missed_already = _grid((1, 1, 0.0), original=0.2)
    scores = np.concatenate(
        [evades_by_padding, evades_by_dilation, out_of_reach, missed_already]
    )
    families = np.array(["dos", "dos", "port_scan", "dos"])
    summary = attack.summarise_attack(scores, families, {"fpr_0.01": 0.5})
    result = summary["fpr_0.01"]

    recall = np.array(result["all"]["robust_recall"])
    assert recall[0, 0] == 0.75  # three of four detected without an attack
    assert recall[-1, -1] == 0.25  # only the flow out of reach is still detected
    assert recall[0, -1] == 0.5  # padding alone evades one more
    assert result["all"]["cheapest"] == {
        "evaded": 2,
        "median_dilation": 1.5,
        "median_padding": 32.0,
    }
    assert result["dos"]["campaign"]["robust_recall"] == pytest.approx(1 / 3)
    assert summary["reach"]["port_scan"] == 0.0
    assert summary["reach"]["dos"] == 1.0
    assert summary["flows"]["all"] == 4


def test_grid_scores_only_allowed_and_valid_perturbations() -> None:
    syn_opened = [(0.0, "f", 0), (0.01, "b", 0), (0.02, "f", 300), (0.05, "b", 900)]
    long_gaps = [(0.0, "f", 0), (3.0, "b", 0), (6.0, "f", 300)]
    flows = flows_frame(
        [
            flow_from_packets(p, count_first_data_packet=False)
            for p in (syn_opened, long_gaps)
        ],
        families=["dos", "dos"],
    )
    flows["syn_flag_count"] = 1.0
    model = DurationModel(cutoff_us=0.1e6)  # syn_opened lasts 0.05 s

    scores, invalid = attack.score_grid(model, flows, COLUMNS)

    assert invalid == 0
    assert scores.shape == (2, len(attack.DILATIONS), len(attack.PADDINGS))
    assert scores[0, 0, 0] == 1.0
    assert scores[0, attack.DILATIONS.index(2.0), 0] == 0.0  # 0.1 s: evades
    assert scores[0, attack.DILATIONS.index(1.5), 0] == 1.0  # 0.075 s: detected
    # A 3 s gap doubled would pass the 5 s activity timeout: refused.
    assert np.isnan(scores[1, attack.DILATIONS.index(2.0), 0])
    allowed = perturb.allowed(flows, perturb.Perturbation(10.0, 1024))
    assert np.isnan(scores[~allowed, -1, -1]).all()


def test_the_e04_configuration_is_valid() -> None:
    root = Path(__file__).resolve().parents[1]
    config = experiment_config.load_config(
        root / "configs" / "experiments" / "E04_constrained_evasion.toml"
    )
    assert config.splits == ("time_block",)
    assert config.research_question == "RQ3"


def test_attack_experiment_writes_records_and_a_summary(tmp_path, monkeypatch) -> None:
    from conftest import make_capture, read_json
    from robustnids import splits
    from robustnids.data.audit import row_hashes
    from robustnids.experiments import runner

    flows = make_capture()
    hashes = row_hashes(flows, schema.FLOW_FEATURE_COLUMNS)
    built, _ = splits.build_all(flows, 1, feature_hashes=hashes)
    for split in built:
        seen = splits.seen_in_train(split.partition, hashes)
        splits.save(split, flows, seen, splits.seed_dir(tmp_path / "splits", 1), "abc")

    def load_split(name, seed):
        return splits.load(
            splits.seed_dir(tmp_path / "splits", seed), name, flows, "abc"
        )

    monkeypatch.setattr(
        runner, "git_state", lambda outputs=None: {"commit": "abc", "dirty": False}
    )
    config = experiment_config.ExperimentConfig(
        id="T04",
        title="test",
        research_question="RQ3",
        splits=("time_block",),
        feature_set="behavioural",
        models=("xgboost",),
        seeds=(1,),
        target_fprs=(0.05, 0.01),
    )
    out = tmp_path / "experiments" / "T04"
    runner.run_experiment(
        config,
        flows,
        load_split,
        "abc",
        out,
        run=defences.run_attack,
        render=attack.render_summary,
    )

    record = read_json(out / "runs" / "time_block" / "xgboost_seed1.json")
    assert record["attack"]["grid"]["dilations"] == list(attack.DILATIONS)
    recall = np.array(record["attack"]["fpr_0.05"]["all"]["robust_recall"], dtype=float)
    assert recall[0, 0] == pytest.approx(
        record["test"]["all"]["operating_points"]["fpr_0.05"]["recall"]
    )
    assert np.all(np.diff(recall, axis=0) <= 1e-12)  # a larger budget never helps
    assert np.all(np.diff(recall, axis=1) <= 1e-12)
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "## Robust recall at fpr_0.05, all attack families" in summary
    assert "## Reach" in summary
