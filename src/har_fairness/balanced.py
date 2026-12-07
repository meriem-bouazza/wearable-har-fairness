"""Balanced-training experiment: equal group shares in every LOSO training set."""

import numpy as np
import pandas as pd

from har_fairness.train_eval import TrainIndexFn, run_loso


def make_balancer(
    window_groups: np.ndarray, window_participants: np.ndarray, balance_on: str, random_state: int
) -> TrainIndexFn:
    """Return a function that downsamples a fold's training indices to balanced groups.

    Args:
        window_groups: group value (e.g. "female"/"male") per window.
        window_participants: participant ID per window.
        balance_on: "windows" keeps all people but downsamples windows so that every
            group contributes the same number of windows; "participants" keeps whole
            people and drops random participants of the larger group.
        random_state: seed; each fold gets its own derived seed.
    """
    if balance_on not in ("windows", "participants"):
        raise ValueError("balance_on must be 'windows' or 'participants'")

    def balance(train_idx: np.ndarray, held_out: str) -> np.ndarray:
        rng = np.random.default_rng([random_state, int.from_bytes(held_out.encode(), "little") % 2**32])
        groups = window_groups[train_idx]
        levels = np.unique(groups)
        if balance_on == "windows":
            n_min = min(np.sum(groups == g) for g in levels)
            keep = [rng.choice(train_idx[groups == g], size=n_min, replace=False) for g in levels]
            return np.sort(np.concatenate(keep))

        people = {g: np.unique(window_participants[train_idx][groups == g]) for g in levels}
        n_min = min(len(p) for p in people.values())
        chosen = np.concatenate([rng.choice(p, size=n_min, replace=False) for p in people.values()])
        return train_idx[np.isin(window_participants[train_idx], chosen)]

    return balance


def run_balanced_loso(
    X: pd.DataFrame | np.ndarray,
    meta: pd.DataFrame,
    group_col: str,
    balance_on: str = "windows",
    n_estimators: int = 200,
    random_state: int = 42,
    score_labels: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """LOSO evaluation where every training set is balanced on ``group_col``.

    ``meta`` holds one row per window with ``participant_id``, ``label`` and the
    group column. Only windows with a known group value are used. The test person
    is always evaluated on all of their windows, as in the unbalanced run.
    ``score_labels`` is passed on to ``run_loso`` (activities in the per-person macro-F1).

    Random downsampling makes the result depend on ``random_state``; the pipeline repeats
    this run for every value in ``seeds`` and averages per person (``run_over_seeds``).
    """
    known = meta[group_col].notna().to_numpy()
    X = np.asarray(X)[known]
    meta = meta[known].reset_index(drop=True)
    balancer = make_balancer(
        meta[group_col].to_numpy(), meta["participant_id"].to_numpy(), balance_on, random_state
    )
    return run_loso(
        X, meta["label"].to_numpy(), meta["participant_id"].to_numpy(),
        n_estimators=n_estimators, random_state=random_state, train_index_fn=balancer,
        score_labels=score_labels,
    )
