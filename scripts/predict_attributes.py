"""Issue #29: can sex and activity level be predicted from the sensor data?

Decision: docs/decisions.md, 2026-12-15 "Predicting sex and activity level from sensor data (#29)".

Same windows, features and joints as run_pipeline.py (load_data, windowing, features), all scored
activities (macro_f1_excluded_activities, i.e. drinking, left out). For each target separately
(sex: male vs female; activity level: active_days >= active_threshold_days vs less active):
    - random forest (n_estimators and the first seed from config.yaml, class_weight="balanced"),
      leave-one-person-out: train on all windows of the other persons, predict every window of the
      held-out person (probability of the positive class: male / active)
    - window prediction = probability > 0.5 (as RandomForestClassifier.predict for two classes)
    - person prediction = majority vote over the person's windows; tie: mean probability > 0.5
    - metrics: person-level balanced accuracy, window-level ROC AUC
    - permutation test: the person labels are shuffled across persons (group sizes kept), the whole
      LOSO is repeated; p = (1 + #null >= observed) / (n_perm + 1). The permutations use smaller
      forests (--perm-trees, default 10 trees: with 200 trees 1,000 permutations take days); the
      observed value for the p-value is computed with the same small forest and seed, the 200-tree
      result is reported next to it. Permutations are drawn up front from default_rng(42).
    - per activity: the same with only the windows of one activity (fewer permutations, --n-perm-activity)
Counter-check for sex: logistic regression on height_cm alone (one row per person, same LOSO,
class_weight="balanced"), with its own permutation test.

Outputs in the results folder (prefix attr_):
    attr_persons.csv              per person: labels, windows, vote share, mean probability,
                                  predicted label and correct, for both targets and the height model
    attr_metrics.csv              per target and model: balanced accuracy, window AUC, permutation p
    attr_per_activity.csv         the same per activity
    attr_permutation_null.csv     every permutation value (target, scope, balanced accuracy, AUC)
    attr_feature_importance_sex.csv   top 15 features (mean decrease in impurity) of a forest
                                  trained on all persons for sex
    attr_permutation_plot.png     balanced accuracy per target vs. the permutation distribution (300 dpi)
    attr_checkpoints/             intermediate results: observed metrics and votes per model, permutation
                                  values per target and scope (appended every 24 permutations). An
                                  interrupted run continues from here when started again with the same
                                  data and settings; --restart starts from scratch.

Usage:
    uv run python scripts/predict_attributes.py
    uv run python scripts/predict_attributes.py --n-perm 100 --n-perm-activity 20   # quick check
    uv run python scripts/predict_attributes.py --restart                           # ignore saved results
"""

import argparse
import contextlib
import hashlib
import io
import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, never open windows

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import LeaveOneGroupOut  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from har_fairness import plots  # noqa: E402
from har_fairness.config import load_config  # noqa: E402
from har_fairness.features import extract_features  # noqa: E402
from har_fairness.load_data import load_all_recordings, load_participants, load_sessions, parse_trial_id  # noqa: E402
from har_fairness.windowing import window_recordings  # noqa: E402

PREFIX = "attr"
N_PERM = 1000
N_PERM_ACTIVITY = 200
PERM_TREES = 10
PERM_SEED = 42
TOP_FEATURES = 15
CHUNK = 24  # permutations per saved chunk (two rounds on 12 cores)
CHECKPOINT_DIR = f"{PREFIX}_checkpoints"
# target name -> (label column, positive class name, negative class name)
TARGETS = {
    "sex": ("male", "men", "women"),
    "activity_level": ("active", "active", "less_active"),
}


# --- labels and voting ------------------------------------------------------------------------

def person_labels(participants: pd.DataFrame, threshold: int) -> pd.DataFrame:
    """One row per person: male (1 = male, 0 = female) and active (1 = active_days >= threshold)."""
    p = participants[["participant_id", "sex", "height_cm", "active_days"]].copy()
    bad_sex = ~p["sex"].isin(["female", "male"])
    if bad_sex.any() or p["active_days"].isna().any():
        raise ValueError(f"sex or active_days missing/invalid for: {p.loc[bad_sex | p['active_days'].isna(), 'participant_id'].tolist()}")
    p["male"] = (p["sex"] == "male").astype(int)
    p["active"] = (p["active_days"] >= threshold).astype(int)
    return p.reset_index(drop=True)


def window_targets(groups: np.ndarray, labels: pd.Series) -> np.ndarray:
    """Label of every window from its person's label (labels indexed by participant_id)."""
    missing = sorted(set(groups) - set(labels.index))
    if missing:
        raise ValueError(f"no label for persons: {missing}")
    return labels.reindex(groups).to_numpy(dtype=int)


def person_vote(groups: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    """Majority vote per person over window predictions (proba > 0.5).

    Tie (as many positive as negative windows): mean probability > 0.5 decides; exactly 0.5 gives
    the negative class, like RandomForestClassifier.predict.
    """
    df = pd.DataFrame({"participant_id": groups, "proba": proba, "vote": (proba > 0.5).astype(int)})
    g = df.groupby("participant_id", sort=True)
    out = pd.DataFrame({"n_windows": g.size(), "positive_votes": g["vote"].sum(), "mean_proba": g["proba"].mean()})
    out["vote_share"] = out["positive_votes"] / out["n_windows"]
    tie = out["positive_votes"] * 2 == out["n_windows"]
    out["tie"] = tie
    out["predicted"] = np.where(tie, (out["mean_proba"] > 0.5).astype(int),
                                (out["positive_votes"] * 2 > out["n_windows"]).astype(int))
    return out.reset_index()


# --- models -----------------------------------------------------------------------------------

def forest(n_estimators: int, seed: int, n_jobs: int) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=n_jobs, class_weight="balanced")


def loso_proba(X: np.ndarray, y: np.ndarray, groups: np.ndarray, model_fn: Callable[[], object]) -> np.ndarray:
    """Probability of class 1 for every window, from the model of the fold that held out its person."""
    proba = np.empty(len(y), dtype=float)
    for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups):
        classes = np.unique(y[train_idx])
        if len(classes) == 1:  # only one class in training (possible in tiny tests): predict it
            proba[test_idx] = float(classes[0])
            continue
        model = model_fn().fit(X[train_idx], y[train_idx])
        proba[test_idx] = model.predict_proba(X[test_idx])[:, list(model.classes_).index(1)]
    return proba


def evaluate(groups: np.ndarray, y_window: np.ndarray, proba: np.ndarray) -> tuple[dict, pd.DataFrame]:
    """Person-level balanced accuracy (majority vote) and window-level ROC AUC."""
    votes = person_vote(groups, proba)
    truth = pd.Series(y_window, index=groups).groupby(level=0).first().reindex(votes["participant_id"]).to_numpy()
    votes["true"] = truth
    votes["correct"] = (votes["predicted"] == votes["true"]).astype(int)
    auc = roc_auc_score(y_window, proba) if len(np.unique(y_window)) == 2 else np.nan
    metrics = {"balanced_accuracy": balanced_accuracy_score(truth, votes["predicted"]), "window_auc": auc,
               "n_persons": len(votes), "n_positive": int(truth.sum()), "n_negative": int((1 - truth).sum()),
               "n_windows": len(y_window), "n_correct": int(votes["correct"].sum())}
    return metrics, votes


def run_target(X, groups, labels: pd.Series, n_estimators: int, seed: int, n_jobs: int = -1) -> tuple[dict, pd.DataFrame]:
    y = window_targets(groups, labels)
    proba = loso_proba(X, y, groups, lambda: forest(n_estimators, seed, n_jobs))
    return evaluate(groups, y, proba)


# --- permutation test -------------------------------------------------------------------------

def permuted_labels(labels: pd.Series, n_perm: int, seed: int = PERM_SEED) -> list[pd.Series]:
    """n_perm shuffles of the person labels across persons (same group sizes), drawn up front."""
    rng = np.random.default_rng(seed)
    values = labels.to_numpy()
    return [pd.Series(rng.permutation(values), index=labels.index) for _ in range(n_perm)]


def permutation_p(observed: float, null: np.ndarray) -> float:
    """One-sided p-value with the observed value counted: (1 + #null >= observed) / (n + 1)."""
    null = np.asarray(null, dtype=float)
    null = null[~np.isnan(null)]
    return float((1 + np.sum(null >= observed - 1e-12)) / (len(null) + 1))


def _one_permutation(X, groups, labels, n_estimators, seed):
    metrics, _ = run_target(X, groups, labels, n_estimators, seed, n_jobs=1)
    return metrics["balanced_accuracy"], metrics["window_auc"]


def permutation_null(X, groups, labels: pd.Series, n_perm: int, n_estimators: int, seed: int,
                     perm_seed: int = PERM_SEED, n_jobs: int = -1, store: Path | None = None,
                     chunk: int = CHUNK) -> pd.DataFrame:
    """Balanced accuracy and window AUC of the full LOSO for every label permutation.

    Permutation k is fixed by perm_seed and k (all shuffles are drawn up front), and every forest
    uses the same seed, so a permutation gives the same result whenever it is computed. With
    ``store`` (a CSV file), finished permutations are appended after every chunk and permutations
    already in the file are not computed again: an interrupted run resumes where it stopped.
    """
    perms = permuted_labels(labels, n_perm, perm_seed)
    done = pd.read_csv(store) if store is not None and Path(store).is_file() else pd.DataFrame(
        columns=["permutation", "balanced_accuracy", "window_auc"])
    done = done[done["permutation"] < n_perm].drop_duplicates("permutation", keep="last")
    todo = sorted(set(range(n_perm)) - set(done["permutation"].astype(int)))
    if store is not None and len(done) and todo:
        print(f"    resuming {Path(store).name}: {len(done)} of {n_perm} permutations already saved")
    t0 = time.time()
    for start in range(0, len(todo), chunk):
        batch = todo[start:start + chunk]
        values = Parallel(n_jobs=n_jobs)(delayed(_one_permutation)(X, groups, perms[k], n_estimators, seed)
                                         for k in batch)
        part = pd.DataFrame(values, columns=["balanced_accuracy", "window_auc"]).assign(permutation=batch)
        part = part[["permutation", "balanced_accuracy", "window_auc"]]
        done = pd.concat([done, part], ignore_index=True)
        if store is not None:
            part.to_csv(store, mode="a", header=not Path(store).is_file(), index=False)
            n_done = len(done)
            if n_done % (chunk * 10) < chunk or n_done == n_perm:
                rate = (time.time() - t0) / (start + len(batch))
                print(f"    {Path(store).name}: {n_done}/{n_perm} ({rate:.1f} s per permutation)")
    return done.sort_values("permutation").reset_index(drop=True).astype(
        {"permutation": int, "balanced_accuracy": float, "window_auc": float})


class Checkpoint:
    """Intermediate results of one run in <results>/attr_checkpoints/ (gitignored with results/).

    run_info.json fixes what the saved results belong to (persons, windows, features, forests,
    seeds). A resumed run with different settings stops instead of mixing results; --restart
    deletes the folder and starts again. The number of permutations is not part of it, so a run
    can be extended with more permutations.
    """

    def __init__(self, folder: Path, run_info: dict, restart: bool = False):
        self.folder = Path(folder)
        if restart and self.folder.is_dir():
            shutil.rmtree(self.folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        info_path = self.folder / "run_info.json"
        if info_path.is_file():
            saved = json.loads(info_path.read_text(encoding="utf-8"))
            if saved != run_info:
                changed = sorted(k for k in set(saved) | set(run_info) if saved.get(k) != run_info.get(k))
                raise ValueError(f"checkpoints in {self.folder} belong to another run (differs in {changed}); "
                                 "use --restart to start again")
            print(f"[resume] using saved results in {self.folder}")
        else:
            info_path.write_text(json.dumps(run_info, indent=1), encoding="utf-8")

    def null_path(self, target: str, scope: str) -> Path:
        return self.folder / f"null_{target}_{scope}.csv"

    def observed(self, key: str, compute: Callable[[], tuple[dict, pd.DataFrame]]) -> tuple[dict, pd.DataFrame]:
        """Metrics and votes of one model fit, computed once and then read from disk."""
        m_path, v_path = self.folder / f"obs_{key}.json", self.folder / f"obs_{key}_votes.csv"
        if m_path.is_file() and v_path.is_file():
            return json.loads(m_path.read_text(encoding="utf-8")), pd.read_csv(v_path)
        metrics, votes = compute()
        votes.to_csv(v_path, index=False)
        m_path.write_text(json.dumps({k: (None if isinstance(v, float) and np.isnan(v) else v)
                                      for k, v in metrics.items()}, default=float), encoding="utf-8")
        return metrics, votes


def height_baseline(persons: pd.DataFrame, target_col: str = "male") -> tuple[dict, pd.DataFrame]:
    """LOSO over persons: logistic regression on height_cm alone (one row per person)."""
    X = persons[["height_cm"]].to_numpy(dtype=float)
    y = persons[target_col].to_numpy(dtype=int)
    groups = persons["participant_id"].to_numpy()
    model_fn = lambda: make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))  # noqa: E731
    proba = loso_proba(X, y, groups, model_fn)
    pred = (proba > 0.5).astype(int)
    table = pd.DataFrame({"participant_id": groups, "height_proba": proba, "height_predicted": pred,
                          "height_correct": (pred == y).astype(int)})
    metrics = {"balanced_accuracy": balanced_accuracy_score(y, pred), "window_auc": np.nan,
               "person_auc": roc_auc_score(y, proba), "n_persons": len(y), "n_positive": int(y.sum()),
               "n_negative": int((1 - y).sum()), "n_windows": np.nan, "n_correct": int((pred == y).sum())}
    return metrics, table


def height_null(persons: pd.DataFrame, n_perm: int, target_col: str = "male", perm_seed: int = PERM_SEED) -> pd.DataFrame:
    labels = persons.set_index("participant_id")[target_col]
    rows = []
    for k, perm in enumerate(permuted_labels(labels, n_perm, perm_seed)):
        m, _ = height_baseline(persons.assign(**{target_col: perm.reindex(persons["participant_id"]).to_numpy()}), target_col)
        rows.append({"permutation": k, "balanced_accuracy": m["balanced_accuracy"], "window_auc": np.nan})
    return pd.DataFrame(rows)


def feature_importance(X: np.ndarray, feature_names: list[str], y: np.ndarray, n_estimators: int, seed: int,
                       top: int = TOP_FEATURES) -> pd.DataFrame:
    model = forest(n_estimators, seed, -1).fit(X, y)
    imp = pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
    return imp.sort_values("importance", ascending=False).head(top).reset_index(drop=True).assign(rank=lambda d: d.index + 1)


# --- figure -----------------------------------------------------------------------------------

def plot_permutations(null: pd.DataFrame, metrics: pd.DataFrame, out_path: Path, note: str) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=False)
    titles = {"sex": "Sex (men vs women)", "activity_level": "Activity level (active vs less active)"}
    for ax, target in zip(axes, TARGETS):
        nd = null[(null["target"] == target) & (null["scope"] == "all")]["balanced_accuracy"]
        ax.hist(nd, bins=np.arange(0, 1.0001, 0.05), color=plots.BLUE_RAMP[1], edgecolor="white",
                label=f"permutations ({len(nd)})")
        m = metrics[metrics["target"] == target].set_index("model")
        small = m.loc["rf_perm_trees"]
        ax.axvline(small["balanced_accuracy"], color=plots.GROUP_COLORS[1], linewidth=2.2,
                   label=f"observed, same forest: {small['balanced_accuracy']:.2f} (p = {small['p_balanced_accuracy']:.3f})")
        ax.axvline(m.loc["rf_main", "balanced_accuracy"], color=plots.GROUP_COLORS[0], linewidth=2, linestyle="--",
                   label=f"main forest: {m.loc['rf_main', 'balanced_accuracy']:.2f}")
        if "height_logreg" in m.index:
            ax.axvline(m.loc["height_logreg", "balanced_accuracy"], color=plots.TEXT, linewidth=1.5, linestyle=":",
                       label=f"height only: {m.loc['height_logreg', 'balanced_accuracy']:.2f}")
        ax.axvline(0.5, color="#999999", linewidth=0.8)
        ax.set_xlim(0, 1)
        ax.set_xlabel("person-level balanced accuracy")
        ax.set_title(titles[target], loc="left", color=plots.TEXT)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.55)  # headroom so the legend sits above the bars
        leg = ax.legend(fontsize=8, loc="upper left", frameon=True, framealpha=1, edgecolor="none")
        leg.set_zorder(5)
        plots._style(ax)
    axes[0].set_ylabel("number of permutations")
    fig.text(0.01, 0.01, plots._wrap(note, fig), fontsize=8, color=plots.TEXT, va="bottom")
    return plots._save(fig, out_path, dpi=300, bottom_margin=0.12)


# --- run --------------------------------------------------------------------------------------

def load_windows(cfg: dict) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Windows and features exactly as in run_pipeline.py."""
    with contextlib.redirect_stdout(io.StringIO()):
        recordings = load_all_recordings(cfg)
    windows, meta, channels = window_recordings(recordings, cfg)
    X = extract_features(windows, channels, cfg["sampling_rate_hz"], norm_only_joints=cfg.get("norm_only_joints") or [])
    names = list(X.columns) if hasattr(X, "columns") else [f"f{i}" for i in range(np.asarray(X).shape[1])]
    return np.asarray(X, dtype=float), meta.reset_index(drop=True), names


def analyze(X: np.ndarray, meta: pd.DataFrame, feature_names: list[str], participants: pd.DataFrame, cfg: dict,
            results_dir: Path, n_perm: int = N_PERM, n_perm_activity: int = N_PERM_ACTIVITY,
            perm_trees: int = PERM_TREES, n_jobs: int = -1, restart: bool = False) -> dict:
    t0 = time.time()
    drop = set(cfg.get("macro_f1_excluded_activities") or [])
    keep = ~meta["label"].isin(drop).to_numpy()
    X, meta = X[keep], meta[keep].reset_index(drop=True)
    persons = person_labels(participants, int(cfg["active_threshold_days"]))
    persons = persons[persons["participant_id"].isin(set(meta["participant_id"]))].reset_index(drop=True)
    meta = meta[meta["participant_id"].isin(set(persons["participant_id"]))]
    X, meta = X[meta.index.to_numpy()], meta.reset_index(drop=True)
    groups = meta["participant_id"].to_numpy()
    n_trees, seed = int(cfg["n_estimators"]), int(list(cfg["seeds"])[0])
    activities = sorted(meta["label"].unique())
    print(f"{len(persons)} persons, {len(meta)} windows, activities: {activities}")
    print(f"  women {int((persons['male'] == 0).sum())}, men {int(persons['male'].sum())}; "
          f"less active {int((persons['active'] == 0).sum())}, active {int(persons['active'].sum())} "
          f"(active_days >= {cfg['active_threshold_days']})")

    run_info = {
        "persons": list(persons["participant_id"]), "labels_male": [int(v) for v in persons["male"]],
        "labels_active": [int(v) for v in persons["active"]], "n_windows": int(len(meta)),
        "activities": activities, "n_features": int(X.shape[1]),
        "data_sha1": hashlib.sha1(np.ascontiguousarray(X).tobytes()).hexdigest(),
        "n_estimators": n_trees, "seed": seed, "perm_trees": perm_trees, "perm_seed": PERM_SEED, "chunk": CHUNK,
    }
    ckpt = Checkpoint(results_dir / CHECKPOINT_DIR, run_info, restart=restart)

    metric_rows, null_rows, act_rows = [], [], []
    person_out = persons[["participant_id", "sex", "height_cm", "active_days", "male", "active"]].copy()
    person_out = person_out.merge(meta.groupby("participant_id").size().rename("n_windows"), on="participant_id")
    for target, (col, pos, neg) in TARGETS.items():
        labels = persons.set_index("participant_id")[col]
        m_main, votes = ckpt.observed(f"{target}_all_main", lambda: run_target(X, groups, labels, n_trees, seed))
        m_small, _ = ckpt.observed(f"{target}_all_perm_trees",
                                   lambda: run_target(X, groups, labels, perm_trees, seed))
        print(f"[{target}] main forest: balanced accuracy {m_main['balanced_accuracy']:.3f}, AUC {m_main['window_auc']:.3f}; "
              f"{perm_trees}-tree forest: {m_small['balanced_accuracy']:.3f} ({time.time() - t0:.0f} s)")
        null = (permutation_null(X, groups, labels, n_perm, perm_trees, seed, n_jobs=n_jobs,
                                 store=ckpt.null_path(target, "all")) if n_perm else None)
        if null is not None:
            null_rows.append(null.assign(target=target, scope="all"))
        for model, m in (("rf_main", m_main), ("rf_perm_trees", m_small)):
            row = {"target": target, "positive": pos, "negative": neg, "model": model,
                   "n_estimators": n_trees if model == "rf_main" else perm_trees, **m}
            if model == "rf_perm_trees" and null is not None:
                row.update(n_perm=n_perm, perm_seed=PERM_SEED,
                           p_balanced_accuracy=permutation_p(m["balanced_accuracy"], null["balanced_accuracy"]),
                           p_window_auc=permutation_p(m["window_auc"], null["window_auc"]),
                           null_ba_mean=null["balanced_accuracy"].mean(),
                           null_ba_95=null["balanced_accuracy"].quantile(0.95),
                           null_auc_mean=null["window_auc"].mean(), null_auc_95=null["window_auc"].quantile(0.95))
            metric_rows.append(row)
        v = votes.set_index("participant_id")
        person_out[f"{target}_vote_share"] = person_out["participant_id"].map(v["vote_share"])
        person_out[f"{target}_mean_proba"] = person_out["participant_id"].map(v["mean_proba"])
        person_out[f"{target}_tie"] = person_out["participant_id"].map(v["tie"])
        person_out[f"{target}_predicted"] = person_out["participant_id"].map(v["predicted"])
        person_out[f"{target}_correct"] = person_out["participant_id"].map(v["correct"])

        # per activity
        for act in activities:
            idx = np.flatnonzero(meta["label"].to_numpy() == act)
            g_a = groups[idx]
            lab_a = labels[labels.index.isin(set(g_a))]
            m_a, _ = ckpt.observed(f"{target}_{act}_main", lambda: run_target(X[idx], g_a, lab_a, n_trees, seed))
            m_a_small, _ = ckpt.observed(f"{target}_{act}_perm_trees",
                                         lambda: run_target(X[idx], g_a, lab_a, perm_trees, seed))
            row = {"target": target, "activity": act, **m_a,
                   "balanced_accuracy_perm_trees": m_a_small["balanced_accuracy"],
                   "window_auc_perm_trees": m_a_small["window_auc"]}
            if n_perm_activity:
                null_a = permutation_null(X[idx], g_a, lab_a, n_perm_activity, perm_trees, seed, n_jobs=n_jobs,
                                          store=ckpt.null_path(target, act))
                null_rows.append(null_a.assign(target=target, scope=act))
                row.update(n_perm=n_perm_activity,
                           p_balanced_accuracy=permutation_p(m_a_small["balanced_accuracy"], null_a["balanced_accuracy"]),
                           p_window_auc=permutation_p(m_a_small["window_auc"], null_a["window_auc"]))
            act_rows.append(row)
            print(f"  [{target}] {act}: balanced accuracy {m_a['balanced_accuracy']:.3f}, AUC {m_a['window_auc']:.3f} "
                  f"({time.time() - t0:.0f} s)")

    # Counter-check: sex from height alone
    m_h, h_table = height_baseline(persons, "male")
    h_null = height_null(persons, n_perm or 0, "male") if n_perm else None
    row = {"target": "sex", "positive": "men", "negative": "women", "model": "height_logreg", "n_estimators": np.nan, **m_h}
    if h_null is not None:
        null_rows.append(h_null.assign(target="sex", scope="height_only"))
        row.update(n_perm=n_perm, perm_seed=PERM_SEED,
                   p_balanced_accuracy=permutation_p(m_h["balanced_accuracy"], h_null["balanced_accuracy"]),
                   null_ba_mean=h_null["balanced_accuracy"].mean(), null_ba_95=h_null["balanced_accuracy"].quantile(0.95))
    metric_rows.append(row)
    person_out = person_out.merge(h_table, on="participant_id", how="left")

    # Feature importances for sex (forest on all persons)
    importance = feature_importance(X, feature_names, window_targets(groups, persons.set_index("participant_id")["male"]),
                                    n_trees, seed)

    metrics = pd.DataFrame(metric_rows)
    per_activity = pd.DataFrame(act_rows)
    null_all = pd.concat(null_rows, ignore_index=True) if null_rows else pd.DataFrame()
    metrics.to_csv(results_dir / f"{PREFIX}_metrics.csv", index=False)
    per_activity.to_csv(results_dir / f"{PREFIX}_per_activity.csv", index=False)
    person_out.to_csv(results_dir / f"{PREFIX}_persons.csv", index=False)
    importance.to_csv(results_dir / f"{PREFIX}_feature_importance_sex.csv", index=False)
    if len(null_all):
        null_all.to_csv(results_dir / f"{PREFIX}_permutation_null.csv", index=False)
        note = (f"Leave-one-person-out, {len(persons)} persons, majority vote over each person's windows. Permutation "
                f"test: person labels shuffled {n_perm} times (seed {PERM_SEED}); permutations and the observed value "
                f"for p use a {perm_trees}-tree forest, the main forest has {n_trees} trees. Grey line: chance (0.5).")
        plot_permutations(null_all, metrics, results_dir / f"{PREFIX}_permutation_plot.png", note)
    print(f"\nWrote {PREFIX}_* to {results_dir} ({time.time() - t0:.0f} s)")
    return {"metrics": metrics, "per_activity": per_activity, "persons": person_out, "importance": importance,
            "null": null_all}


def run(config: Path | None = None, results_dir: Path | None = None, n_perm: int = N_PERM,
        n_perm_activity: int = N_PERM_ACTIVITY, perm_trees: int = PERM_TREES, restart: bool = False) -> dict:
    cfg = load_config(config)
    results_dir = Path(results_dir or Path(cfg["results_dir"]) / "real")
    results_dir.mkdir(parents=True, exist_ok=True)
    participants = load_participants(cfg["metadata_path"])
    X, meta, names = load_windows(cfg)
    sessions_path = Path(cfg["metadata_path"]).with_name("sessions.csv")
    if sessions_path.is_file():
        sessions = load_sessions(sessions_path)
        used = sorted({parse_trial_id(t)["session"] for t in meta["trial_id"]})
        not_listed = sorted(set(used) - set(sessions["session_id"]))
        no_windows = sorted(set(sessions["session_id"]) - set(used) - set(cfg.get("excluded_sessions") or []))
        print(f"sessions with windows: {len(used)} {used}")
        if not_listed:
            print(f"[warn] sessions with windows but not in sessions.csv: {not_listed}")
        if no_windows:
            print(f"[note] sessions in sessions.csv without windows: {no_windows}")
    return analyze(X, meta, names, participants, cfg, results_dir, n_perm, n_perm_activity, perm_trees,
                   restart=restart)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="path to config.yaml")
    parser.add_argument("--results-dir", type=Path, default=None, help="results folder (default: results/real)")
    parser.add_argument("--n-perm", type=int, default=N_PERM, help=f"permutations per target (default {N_PERM}; 0 = none)")
    parser.add_argument("--n-perm-activity", type=int, default=N_PERM_ACTIVITY,
                        help=f"permutations per target and activity (default {N_PERM_ACTIVITY})")
    parser.add_argument("--perm-trees", type=int, default=PERM_TREES,
                        help=f"trees of the forests in the permutation test (default {PERM_TREES})")
    parser.add_argument("--restart", action="store_true",
                        help=f"delete saved intermediate results ({CHECKPOINT_DIR}/) and start again")
    args = parser.parse_args(argv)
    try:
        run(args.config, args.results_dir, args.n_perm, args.n_perm_activity, args.perm_trees, args.restart)
    except ValueError as err:
        raise SystemExit(f"[error] {err}") from err


if __name__ == "__main__":
    main()
