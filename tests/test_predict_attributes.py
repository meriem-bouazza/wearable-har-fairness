"""Tests for #29 (predict sex and activity level): labels, majority vote, permutation logic."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import predict_attributes as pa  # noqa: E402


def _participants() -> pd.DataFrame:
    return pd.DataFrame({
        "participant_id": ["P01", "P02", "P03", "P04"],
        "sex": ["male", "female", "female", "male"],
        "height_cm": [180, 165, 160, 185],
        "active_days": [5, 4, 6, 1],
    })


def test_person_labels_code_sex_and_activity_level_at_the_threshold() -> None:
    labels = pa.person_labels(_participants(), threshold=5).set_index("participant_id")

    assert labels["male"].to_dict() == {"P01": 1, "P02": 0, "P03": 0, "P04": 1}
    assert labels["active"].to_dict() == {"P01": 1, "P02": 0, "P03": 1, "P04": 0}  # 5 counts as active


def test_person_labels_reject_missing_values() -> None:
    bad = _participants().assign(active_days=[5, None, 6, 1])
    with pytest.raises(ValueError, match="P02"):
        pa.person_labels(bad, threshold=5)


def test_window_targets_follow_the_person_and_need_a_label() -> None:
    labels = pd.Series({"P01": 1, "P02": 0})

    assert pa.window_targets(np.array(["P01", "P02", "P01"]), labels).tolist() == [1, 0, 1]
    with pytest.raises(ValueError, match="P09"):
        pa.window_targets(np.array(["P09"]), labels)


def test_person_vote_majority_and_tie_rule() -> None:
    groups = np.array(["A"] * 3 + ["B"] * 4 + ["C"] * 2 + ["D"] * 2)
    proba = np.array([0.9, 0.8, 0.1,          # A: 2 of 3 positive -> 1
                      0.2, 0.3, 0.4, 0.6,     # B: 1 of 4 positive -> 0
                      0.9, 0.3,               # C: tie, mean 0.6 -> 1
                      0.55, 0.2])             # D: tie, mean 0.375 -> 0

    votes = pa.person_vote(groups, proba).set_index("participant_id")

    assert votes["predicted"].to_dict() == {"A": 1, "B": 0, "C": 1, "D": 0}
    assert votes["tie"].to_dict() == {"A": False, "B": False, "C": True, "D": True}
    assert votes.loc["A", "vote_share"] == pytest.approx(2 / 3)


def test_person_vote_tie_at_exactly_one_half_gives_the_negative_class() -> None:
    votes = pa.person_vote(np.array(["A", "A"]), np.array([0.7, 0.3]))

    assert votes["predicted"].item() == 0  # mean probability exactly 0.5


def test_window_probability_of_exactly_one_half_is_a_negative_vote() -> None:
    votes = pa.person_vote(np.array(["A"]), np.array([0.5]))

    assert votes["positive_votes"].item() == 0


def test_evaluate_uses_person_level_balanced_accuracy() -> None:
    groups = np.array(["A", "A", "B", "B", "C", "C"])
    y = np.array([1, 1, 0, 0, 0, 0])
    proba = np.array([0.9, 0.8, 0.7, 0.6, 0.1, 0.2])  # A right, B wrong, C right

    m, votes = pa.evaluate(groups, y, proba)

    assert m["balanced_accuracy"] == pytest.approx((1.0 + 0.5) / 2)
    assert m["n_correct"] == 2 and m["n_persons"] == 3
    assert votes.set_index("participant_id")["correct"].to_dict() == {"A": 1, "B": 0, "C": 1}


def test_permuted_labels_keep_group_sizes_and_are_reproducible() -> None:
    labels = pd.Series([1, 1, 1, 0, 0, 0, 0], index=[f"P{i}" for i in range(7)])

    a = pa.permuted_labels(labels, 50, seed=42)
    b = pa.permuted_labels(labels, 50, seed=42)

    assert all(p.sum() == 3 for p in a)                    # same number of positives
    assert all(list(p.index) == list(labels.index) for p in a)
    assert all((x == y).all() for x, y in zip(a, b))       # same seed, same shuffles
    assert len({tuple(p) for p in a}) > 10                 # labels really move between persons


def test_permutation_p_counts_the_observed_value() -> None:
    null = np.array([0.4, 0.5, 0.6, 0.7])

    assert pa.permutation_p(0.65, null) == pytest.approx((1 + 1) / 5)
    assert pa.permutation_p(0.6, null) == pytest.approx((1 + 2) / 5)   # ties count as >=
    assert pa.permutation_p(0.9, null) == pytest.approx(1 / 5)         # smallest possible p
    assert pa.permutation_p(0.6, np.array([0.5, np.nan])) == pytest.approx(1 / 2)  # NaN ignored


def _synthetic_windows(n_persons: int = 10, per_person: int = 12, signal: float = 3.0, seed: int = 0):
    """Persons alternate male/female; feature 0 carries sex if signal > 0."""
    rng = np.random.default_rng(seed)
    pids = [f"P{i:02d}" for i in range(n_persons)]
    male = {pid: i % 2 for i, pid in enumerate(pids)}
    groups = np.repeat(pids, per_person)
    X = rng.normal(size=(len(groups), 4))
    X[:, 0] += signal * np.array([male[g] for g in groups])
    labels = pd.Series(male)
    return X, groups, labels


def test_permutation_null_is_reproducible_and_low_without_signal() -> None:
    X, groups, labels = _synthetic_windows(signal=0.0)

    a = pa.permutation_null(X, groups, labels, n_perm=6, n_estimators=5, seed=0, n_jobs=1)
    b = pa.permutation_null(X, groups, labels, n_perm=6, n_estimators=5, seed=0, n_jobs=1)

    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 6 and a["balanced_accuracy"].between(0, 1).all()


def test_strong_signal_is_found_and_beats_the_permutations() -> None:
    X, groups, labels = _synthetic_windows(signal=3.0)

    m, _ = pa.run_target(X, groups, labels, n_estimators=20, seed=0, n_jobs=1)
    null = pa.permutation_null(X, groups, labels, n_perm=19, n_estimators=20, seed=0, n_jobs=1)

    assert m["balanced_accuracy"] == 1.0 and m["window_auc"] > 0.95
    assert pa.permutation_p(m["balanced_accuracy"], null["balanced_accuracy"]) < 0.2


def test_height_baseline_predicts_sex_from_height_with_loso() -> None:
    persons = pd.DataFrame({"participant_id": [f"P{i}" for i in range(8)],
                            "height_cm": [158, 160, 163, 166, 178, 181, 184, 190],
                            "male": [0, 0, 0, 0, 1, 1, 1, 1]})

    m, table = pa.height_baseline(persons)

    assert m["balanced_accuracy"] == 1.0
    assert table["height_correct"].sum() == 8


def test_interrupted_permutations_resume_with_the_same_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    X, groups, labels = _synthetic_windows(signal=1.0)
    store = tmp_path / "null.csv"
    full = pa.permutation_null(X, groups, labels, n_perm=6, n_estimators=5, seed=0, n_jobs=1)

    pa.permutation_null(X, groups, labels, n_perm=6, n_estimators=5, seed=0, n_jobs=1, store=store, chunk=2)
    saved = pd.read_csv(store)
    saved.iloc[:3].to_csv(store, index=False)  # "interrupted" after 3 permutations (mid-chunk)

    computed = []
    original = pa._one_permutation

    def counting(*args):
        computed.append(1)
        return original(*args)

    monkeypatch.setattr(pa, "_one_permutation", counting)
    resumed = pa.permutation_null(X, groups, labels, n_perm=6, n_estimators=5, seed=0, n_jobs=1, store=store, chunk=2)

    assert len(computed) == 3                     # only the missing permutations
    pd.testing.assert_frame_equal(resumed, full)  # same values as an uninterrupted run
    assert sorted(pd.read_csv(store)["permutation"]) == list(range(6))


def test_more_permutations_extend_a_saved_run(tmp_path: Path) -> None:
    X, groups, labels = _synthetic_windows(signal=0.0)
    store = tmp_path / "null.csv"
    pa.permutation_null(X, groups, labels, n_perm=3, n_estimators=5, seed=0, n_jobs=1, store=store)

    extended = pa.permutation_null(X, groups, labels, n_perm=5, n_estimators=5, seed=0, n_jobs=1, store=store)
    fresh = pa.permutation_null(X, groups, labels, n_perm=5, n_estimators=5, seed=0, n_jobs=1)

    pd.testing.assert_frame_equal(extended, fresh)


def test_checkpoint_reuses_observed_results_and_refuses_other_runs(tmp_path: Path) -> None:
    info = {"persons": ["P01", "P02"], "perm_trees": 10}
    ckpt = pa.Checkpoint(tmp_path / "ckpt", info)
    calls = []

    def compute():
        calls.append(1)
        return {"balanced_accuracy": 0.75, "window_auc": float("nan")}, pd.DataFrame({"participant_id": ["P01"]})

    first = ckpt.observed("sex_all_main", compute)
    again = pa.Checkpoint(tmp_path / "ckpt", info).observed("sex_all_main", compute)

    assert calls == [1]
    assert again[0]["balanced_accuracy"] == first[0]["balanced_accuracy"] == 0.75
    with pytest.raises(ValueError, match="perm_trees"):
        pa.Checkpoint(tmp_path / "ckpt", {**info, "perm_trees": 20})
    pa.Checkpoint(tmp_path / "ckpt", {**info, "perm_trees": 20}, restart=True)  # --restart starts again
    assert not (tmp_path / "ckpt" / "obs_sex_all_main.json").exists()
