"""Random forest with leave-one-subject-out (LOSO) evaluation."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import LeaveOneGroupOut

# Optional hook to change the training set of a fold: (train_idx, held_out_participant) -> new train_idx.
TrainIndexFn = Callable[[np.ndarray, str], np.ndarray]


def person_scores(
    participant_id: str, y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[dict, list[dict]]:
    """Macro-F1 for one person and F1 per activity of that person.

    Macro-F1 is averaged over the activities the person actually performed
    (``labels=`` their true classes), so classes missing for this person do not
    count as zero. Predictions of other classes still lower recall.
    """
    classes = np.unique(y_true)
    macro = f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)
    per_class = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    person = {
        "participant_id": participant_id,
        "macro_f1": macro,
        "accuracy": float(np.mean(y_true == y_pred)),
        "n_windows": len(y_true),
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
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Train one random forest per held-out participant and score that participant.

    Args:
        X: feature matrix (n_windows, n_features).
        y: activity label per window.
        groups: participant ID per window (LOSO groups; use Pxx, not the trial ID,
            because one participant can have several sessions).
        n_estimators: number of trees.
        random_state: seed for the forest (and passed through for reproducibility).
        train_index_fn: optional function that changes the training indices of a
            fold, used by the balanced-training experiment.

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
        model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state, n_jobs=-1, class_weight="balanced"
        )
        model.fit(X[train_idx], y[train_idx])
        predictions[test_idx] = model.predict(X[test_idx])

        person, acts = person_scores(held_out, y[test_idx], predictions[test_idx])
        persons.append(person)
        activities.extend(acts)

    return pd.DataFrame(persons), pd.DataFrame(activities), predictions
