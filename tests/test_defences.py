import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import make_consistent_capture, read_json
from robustnids import splits
from robustnids.adversarial import attack, defences, perturb
from robustnids.adversarial.constraints import satisfies_constraints
from robustnids.data import cicids2017 as schema
from robustnids.experiments import config as experiment_config
from robustnids.experiments import runner

COLUMNS = list(schema.FLOW_FEATURE_COLUMNS)


class BytesModel:
    """Scores fall as forward bytes grow, so padding lowers the score."""

    def predict_proba(self, features):
        score = 1.0 / (1.0 + features["total_length_of_fwd_packet"].to_numpy() / 1e3)
        return np.column_stack([1 - score, score])


@pytest.fixture(scope="module")
def capture():
    return make_consistent_capture()


def _config(**overrides) -> experiment_config.ExperimentConfig:
    settings = {
        "id": "T05",
        "title": "test",
        "research_question": "RQ4",
        "splits": ("time_block",),
        "feature_set": "behavioural",
        "models": ("xgboost",),
        "seeds": (1,),
        "target_fprs": (0.05, 0.01),
    }
    return experiment_config.ExperimentConfig(**{**settings, **overrides})


def test_pairs_are_the_grid_without_the_identity() -> None:
    assert len(defences.PAIRS) == len(attack.DILATIONS) * len(attack.PADDINGS) - 1
    assert not any(pair.is_identity for pair in defences.PAIRS)


def test_training_attacks_come_only_from_training_and_respect_the_cap(
    capture,
) -> None:
    flows, split = capture
    chosen = defences.training_attacks(flows, split, seed=1, cap=20)
    rows = flows.index.get_indexer(chosen.index)

    assert (split.partition[rows] == splits.TRAIN).all()
    assert chosen["is_attack"].all()
    assert chosen["family"].astype(str).value_counts().max() <= 20
    again = defences.training_attacks(flows, split, seed=1, cap=20)
    assert chosen.index.equals(again.index)  # the run's seed fixes the sample


def test_random_choices_pick_only_allowed_pairs() -> None:
    allowed = np.zeros((3, len(defences.PAIRS)), dtype=bool)
    allowed[0, 5] = True
    allowed[1, [2, 7, 40]] = True
    choices = defences.random_choices(allowed, np.random.default_rng(0))

    assert choices[0] == 5
    assert choices[1] in (2, 7, 40)
    assert choices[2] == -1  # nothing allowed


def test_random_choices_are_uniform_over_the_allowed_pairs() -> None:
    allowed = np.zeros((30_000, len(defences.PAIRS)), dtype=bool)
    allowed[:, [0, 10, 20]] = True
    choices = defences.random_choices(allowed, np.random.default_rng(0))
    shares = np.bincount(choices, minlength=len(defences.PAIRS))[[0, 10, 20]] / 30_000
    assert shares == pytest.approx([1 / 3] * 3, abs=0.02)


def test_worst_case_choice_is_the_lowest_scoring_allowed_pair(capture) -> None:
    flows, split = capture
    targets = defences.training_attacks(flows, split, seed=1, cap=10)
    model = BytesModel()

    choices = defences.worst_case_choices(model, targets, COLUMNS)
    scores, _ = attack.score_grid(model, targets, COLUMNS)
    flat = scores.reshape(len(targets), -1)[:, 1:]
    reachable = choices >= 0

    assert reachable.any()
    chosen = flat[np.flatnonzero(reachable), choices[reachable]]
    assert chosen == pytest.approx(np.nanmin(flat[reachable], axis=1))
    # Padding lowers this model's score, so the most padding allowed wins.
    paddings = np.array([defences.PAIRS[i].padding for i in choices[reachable]])
    assert (paddings > 0).all()


def test_applied_choices_are_valid_attacks_with_the_chosen_pair(capture) -> None:
    flows, split = capture
    targets = defences.training_attacks(flows, split, seed=1, cap=30)
    choices = defences.random_choices(
        defences.allowed_pairs(targets), np.random.default_rng(1)
    )
    added, counts = defences.apply_choices(targets, choices)

    assert counts["invalid_perturbations"] == 0
    assert counts["added"] + counts["unreachable"] == len(targets)
    assert sum(counts["pairs"].values()) == counts["added"]
    assert satisfies_constraints(added).all()
    assert added["is_attack"].all()
    for index in np.flatnonzero(choices >= 0)[:20]:
        expected, _ = perturb.apply(
            targets.iloc[[index]], defences.PAIRS[choices[index]]
        )
        row = added.loc[[targets.index[index]], COLUMNS]
        pd.testing.assert_frame_equal(row, expected[COLUMNS])


def test_defence_none_is_the_baseline_run(capture) -> None:
    flows, split = capture
    config = _config()
    baseline, _ = runner.train_and_evaluate(config, "xgboost", 1, flows, split)
    record, _ = defences.train(config, "xgboost", 1, flows, split)

    assert record["defence"] == {"name": "none"}
    assert record["thresholds"] == baseline["thresholds"]
    assert json.dumps(record["test"], default=str) == json.dumps(
        baseline["test"], default=str
    )


@pytest.mark.parametrize("defence", ["augmentation", "adversarial_training"])
def test_defended_runs_add_valid_training_attacks_and_keep_the_test_set(
    capture, defence: str
) -> None:
    flows, split = capture
    baseline, _ = runner.train_and_evaluate(_config(), "xgboost", 1, flows, split)
    record, model = defences.train(_config(defence=defence), "xgboost", 1, flows, split)
    details = record["defence"]

    assert details["name"] == defence
    assert details["invalid_perturbations"] == 0
    assert details["added"] > 0
    assert record["partition_sizes"]["extra_training"] == details["added"]
    assert record["partition_sizes"] == {
        **baseline["partition_sizes"],
        "extra_training": details["added"],
    }
    assert (
        record["test"]["all"]["ranking"]["flows"]
        == (baseline["test"]["all"]["ranking"]["flows"])
    )
    if defence == "adversarial_training":
        assert details["base"]["test_recall"] == {
            name: point["recall"]
            for name, point in baseline["test"]["all"]["operating_points"].items()
        }


def test_defended_attack_experiment_writes_records(
    capture, tmp_path: Path, monkeypatch
) -> None:
    flows, split = capture
    monkeypatch.setattr(
        runner, "git_state", lambda outputs=None: {"commit": "abc", "dirty": False}
    )
    config = _config(defence="adversarial_training")
    out = tmp_path / "experiments" / "T05"
    runner.run_experiment(
        config,
        flows,
        lambda name, seed: split,
        "abc",
        out,
        run=defences.run_attack,
        render=attack.render_summary,
    )
    record = read_json(out / "runs" / "time_block" / "xgboost_seed1.json")

    assert record["defence"]["name"] == "adversarial_training"
    assert record["attack"]["invalid_perturbations"] == 0
    assert "defence: `adversarial_training`" in (out / "summary.md").read_text(
        encoding="utf-8"
    )


def test_e05_and_e06_configurations_pair_each_defence_with_both_evaluations() -> None:
    root = Path(__file__).resolve().parents[1] / "configs" / "experiments"
    e03 = experiment_config.load_config(root / "E03_unseen_families.toml")
    pairs = {}
    for path in sorted(root.glob("E0[56]?_*.toml")):
        config = experiment_config.load_config(path)
        pairs.setdefault(path.name[3], {})[path.name[:3]] = config

    assert sorted(pairs) == ["a", "b", "c", "d"]
    for e05_e06 in pairs.values():
        e05, e06 = e05_e06["E05"], e05_e06["E06"]
        assert (e05.defence, e05.feature_set) == (e06.defence, e06.feature_set)
        assert e05.splits == ("time_block",)
        assert e06.splits == (*e03.splits, "day_forward")
        assert e05.target_fprs == e06.target_fprs == (0.01, 0.001, 0.02, 0.06)
        assert e05.seeds == e06.seeds == (42, 43, 44)
    assert {p["E05"].defence for p in pairs.values()} == {
        "none",
        "augmentation",
        "adversarial_training",
    }
    assert pairs["b"]["E05"].feature_set == "invariant"


def _augmentation_choices(flows, split, seed=1):
    chosen = defences.training_attacks(flows, split, seed)
    allowed = defences.allowed_pairs(chosen)
    return chosen, defences.random_choices(allowed, np.random.default_rng(seed))


def test_duplication_adds_the_flows_augmentation_would_perturb_unchanged(
    capture,
) -> None:
    flows, split = capture
    chosen, choices = _augmentation_choices(flows, split)
    augmented, _ = defences.apply_choices(chosen, choices)

    added, counts = defences.duplicated(chosen, choices)

    assert counts["added"] == len(augmented) > 0
    assert sorted(added.index) == sorted(augmented.index)
    pd.testing.assert_frame_equal(added, chosen.loc[added.index])


def test_jitter_changes_each_feature_by_the_augmented_amount_with_a_random_sign(
    capture,
) -> None:
    flows, split = capture
    chosen, choices = _augmentation_choices(flows, split)
    augmented, _ = defences.apply_choices(chosen, choices)
    columns = COLUMNS

    added, counts = defences.jittered(
        chosen, choices, columns, np.random.default_rng(0)
    )

    original = chosen.loc[added.index, columns].to_numpy(dtype=float)
    change = augmented.loc[added.index, columns].to_numpy(dtype=float) - original
    moved = added[columns].to_numpy(dtype=float) - original
    upward, downward = np.isclose(moved, change), np.isclose(moved, -change)
    clipped = np.isclose(added[columns].to_numpy(dtype=float), 0.0)
    assert counts["added"] == len(augmented)
    assert (upward | downward | clipped).all()
    assert (added[columns].to_numpy(dtype=float)[original >= 0] >= 0).all()
    changed = change != 0
    assert upward[changed].any() and downward[changed].any()  # both signs occur


@pytest.mark.parametrize("control", ["duplication", "jitter"])
def test_controls_add_as_many_training_flows_as_augmentation(
    capture, control: str
) -> None:
    flows, split = capture
    augmented, _ = defences.train(
        _config(defence="augmentation"), "xgboost", 1, flows, split
    )
    record, _ = defences.train(_config(defence=control), "xgboost", 1, flows, split)

    assert record["defence"]["name"] == control
    assert record["defence"]["added"] == augmented["defence"]["added"] > 0
    assert record["partition_sizes"] == augmented["partition_sizes"]
    assert (
        record["test"]["all"]["ranking"]["flows"]
        == augmented["test"]["all"]["ranking"]["flows"]
    )
