"""Random forest with leave-one-subject-out (LOSO) evaluation."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline

# Optional hook to change the training set of a fold: (train_idx, held_out_participant) -> new train_idx.
TrainIndexFn = Callable[[np.ndarray, str], np.ndarray]
# Optional hook to use another classifier: () -> new, unfitted estimator (called once per fold).
ModelFn = Callable[[], ClassifierMixin | Pipeline]


def person_scores(
    participant_id: str, y_true: np.ndarray, y_pred: np.ndarray, score_labels: list[str] | None = None
) -> tuple[dict, list[dict]]:
    """Macro-F1 for one person and F1 per activity of that person.

    Macro-F1 is averaged over the activities the person actually performed
    (``labels=`` their true classes), so classes missing for this person do not
    count as zero. Predictions of other classes still lower recall.

    ``score_labels`` is the explicit list of activities that may enter the macro-F1
    and the per-activity rows (None = all). Only those that occur for this person are
    averaged; the others are listed in ``missing_activities`` (";"-separated, "" if none).
    Activities outside ``score_labels`` are still trained and predicted: a window of such
    an activity predicted as a scored activity lowers that activity's precision, and a
    scored window predicted as it lowers recall.
    """
    present = set(np.unique(y_true))
    if score_labels is None:
        classes, missing = np.array(sorted(present), dtype=object), []
    else:
        classes = np.array([c for c in score_labels if c in present], dtype=object)
        missing = [c for c in score_labels if c not in present]
    macro = f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)
    per_class = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    person = {
        "participant_id": participant_id,
        "macro_f1": macro,
        "accuracy": float(np.mean(y_true == y_pred)),
        "n_windows": len(y_true),
        "n_scored_activities": len(classes),
        "missing_activities": ";".join(missing),
    }
    activities = [
        {"participant_id": participant_id, "activity": c, "f1": f, "support": int(np.sum(y_true == c))}
        for c, f in zip(classes, per_class)
    ]
    return person, activities


def run_loso(
    X: pd.DataFrame | np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_estimators: int = 200,
    random_state: int = 42,
    train_index_fn: TrainIndexFn | None = None,
    score_labels: list[str] | None = None,
    model_fn: ModelFn | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Train one model (default: random forest) per held-out participant and score that participant.

    Args:
        X: feature matrix (n_windows, n_features).
        y: activity label per window.
        groups: participant ID per window (LOSO groups; use Pxx, not the trial ID,
            because one participant can have several sessions).
        n_estimators: number of trees.
        random_state: seed for the forest (and passed through for reproducibility).
        train_index_fn: optional function that changes the training indices of a
            fold, used by the balanced-training experiment.
        score_labels: explicit list of activities in the per-person macro-F1 and the
            per-activity rows (see ``person_scores``); None = all activities.
        model_fn: optional function that returns a new classifier for every fold, used by
            the model comparison; ``n_estimators`` and ``random_state`` are then ignored.

    Returns:
        per_person (participant_id, macro_f1, accuracy, n_windows),
        per_person_activity (participant_id, activity, f1, support),
        predictions for every window (aligned with ``y``).
    """
    X = np.asarray(X)
    y = np.asarray(y)
    groups = np.asarray(groups)
    predictions = np.empty(len(y), dtype=object)
    persons, activities = [], []

    for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups):
        held_out = str(groups[test_idx][0])
        if train_index_fn is not None:
            train_idx = train_index_fn(train_idx, held_out)
        if model_fn is not None:
            model = model_fn()
        else:
            model = RandomForestClassifier(
                n_estimators=n_estimators, random_state=random_state, n_jobs=-1, class_weight="balanced"
            )
        model.fit(X[train_idx], y[train_idx])
        predictions[test_idx] = model.predict(X[test_idx])

        person, acts = person_scores(held_out, y[test_idx], predictions[test_idx], score_labels)
        persons.append(person)
        activities.extend(acts)

    return pd.DataFrame(persons), pd.DataFrame(activities), predictions


def overall_class_f1(y_true: np.ndarray, y_pred: np.ndarray, little_data: list[str] | tuple[str, ...] = ()) -> pd.DataFrame:
    """F1 per activity over all LOSO predictions pooled across persons.

    Activities in ``little_data`` get the note "little data"; they are reported only
    here, not in the per-person scores.
    """
    classes = np.unique(np.asarray(y_true))
    f1 = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    return pd.DataFrame({
        "activity": classes,
        "f1": f1,
        "support": [int(np.sum(np.asarray(y_true) == c)) for c in classes],
        "note": ["little data" if c in little_data else "" for c in classes],
    })


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> pd.DataFrame:
    """Window counts: rows = true activity, columns = predicted activity, both in ``labels`` order."""
    counts = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(counts, index=pd.Index(labels, name="true"), columns=pd.Index(labels, name="predicted"))


def most_confused_pairs(confusion: pd.DataFrame, top: int | None = None) -> pd.DataFrame:
    """Off-diagonal cells of a confusion matrix, largest share of the true activity first.

    ``share_of_true`` = windows of the true activity predicted as the other one, divided by
    all windows of the true activity (the recall the true activity loses to that pair).
    """
    totals = confusion.sum(axis=1)
    rows = [
        {"true": t, "predicted": p, "windows": confusion.loc[t, p], "share_of_true": confusion.loc[t, p] / totals[t]}
        for t in confusion.index for p in confusion.columns
        if t != p and totals[t] > 0 and confusion.loc[t, p] > 0
    ]
    pairs = pd.DataFrame(rows, columns=["true", "predicted", "windows", "share_of_true"])
    pairs = pairs.sort_values(["share_of_true", "windows"], ascending=False, ignore_index=True)
    return pairs if top is None else pairs.head(top)


def run_over_seeds(
    run_one: Callable[[int], tuple[pd.DataFrame, pd.DataFrame, np.ndarray]],
    seeds: list[int],
    y: np.ndarray,
    little_data: list[str] | tuple[str, ...] = (),
) -> dict[str, pd.DataFrame]:
    """Repeat a LOSO run once per seed and average the scores over the seeds.

    ``run_one(seed)`` returns the output of ``run_loso`` for that seed. Returns:
        per_person: one row per person, ``macro_f1`` = mean over seeds,
            ``macro_f1_sd_seeds`` = SD over seeds (ddof=1), plus the fold information.
        per_activity: one row per person and activity, ``f1`` = mean over seeds, ``f1_sd_seeds``.
        per_seed_person: the per-person rows of every seed (column ``seed``).
        class_f1: pooled F1 per activity (``overall_class_f1``), mean and SD over seeds.
        confusion: pooled confusion matrix (all activities, rows = true), mean window
            counts over seeds.
    """
    labels = sorted(set(np.asarray(y)))
    persons, activities, classes, confusions = [], [], [], []
    for seed in seeds:
        person, activity, predictions = run_one(seed)
        persons.append(person.assign(seed=seed))
        activities.append(activity.assign(seed=seed))
        classes.append(overall_class_f1(y, predictions, little_data).assign(seed=seed))
        confusions.append(confusion_counts(y, predictions, labels))
    per_seed_person = pd.concat(persons, ignore_index=True)
    per_seed_activity = pd.concat(activities, ignore_index=True)
    per_seed_class = pd.concat(classes, ignore_index=True)

    fixed = ["participant_id", "n_windows", "n_scored_activities", "missing_activities"]
    per_person = per_seed_person.groupby(fixed, sort=True).agg(
        macro_f1=("macro_f1", "mean"), macro_f1_sd_seeds=("macro_f1", "std"),
        accuracy=("accuracy", "mean"), n_seeds=("seed", "nunique"),
    ).reset_index()
    per_activity = per_seed_activity.groupby(["participant_id", "activity", "support"], sort=True).agg(
        f1=("f1", "mean"), f1_sd_seeds=("f1", "std"),
    ).reset_index()
    class_f1 = per_seed_class.groupby(["activity", "support", "note"], sort=True).agg(
        f1=("f1", "mean"), f1_sd_seeds=("f1", "std"),
    ).reset_index()
    return {
        "per_person": per_person, "per_activity": per_activity,
        "per_seed_person": per_seed_person, "class_f1": class_f1,
        "confusion": sum(confusions) / len(confusions),
    }
