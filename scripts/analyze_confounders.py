"""Sub-question 2 (#23): is body height a confounder? Models on existing LOSO results (no training).

Model decision: docs/decisions.md, 2026-12-15 "Model for sub-question 2 (#23)".

Main model (linear mixed-effects, statsmodels mixedlm, REML), one row per person and activity
(8 activities, drinking excluded):
    f1 ~ male * C(activity, Sum) + active_days + height_cm + scenario + sensor set + (1 | person)
    - male = 1 for men, 0 for women; with sum coding of activity the coefficient of `male` is the
      men - women difference averaged over the 8 activities (unweighted)
    - scenario: dummies SC02 and both (reference SC01); sensor set: dummies B and both (reference A)
    - "both" = the person's sessions differ in scenario or sensor set. If the two "both" dummies are
      identical (the same persons), they cannot both be estimated; they are then merged into one
      term `both_sessions` (decision of 2026-12-15: in the 20-person run only P12 is "both")
The same model without height_cm shows whether height changes the sex coefficient. Each mixed
model is fitted with Powell, Nelder-Mead and statsmodels' default chain (bfgs, lbfgs, cg); it counts
as converged if at least two optimizers reach the same optimum, and the fit with the highest REML
log-likelihood is used. If the main model does not converge, the interaction is dropped
(male + C(activity) + ...), and this is reported.

Counter-check (OLS, one row per person): macro_f1 ~ C(sex) + active_days + height_cm, and without height.

Sessions per person come from the LOSO run itself: loso_sessions.csv (written by run_pipeline.py
next to per_person_f1.csv; one row per session whose windows were predicted). Scenario and sensor
set of these sessions are read from data/metadata/sessions.csv. The windows per person in
loso_sessions.csv must add up to n_windows in per_person_f1.csv; otherwise the script stops.

Robustness checks (docs/decisions.md, 2026-12-15):
    - cluster bootstrap: persons resampled with replacement (--n-boot, default 2000, seed 42);
      per resample the main model (with height) is fitted with Powell and Nelder-Mead and counts
      only if both reach the same optimum; percentile 95 % CI of the sex and height coefficients
    - exploratory: person x activity cells with |standardised residual| > 3 in the main model are
      dropped and the mixed models with and without height are refitted

Outputs in the results folder (prefix subq2_):
    subq2_persons.csv              person table used (sex, height, active days, scenario, sensor set, sessions)
    subq2_correlations.csv         Pearson correlations of the person-level predictors (dummies 0/1)
    subq2_vif.csv                  VIF of the fixed effects at person level, as logged and as used
    subq2_model_info.csv           formula, n, convergence (optimizers), warnings, variance components,
                                   joint Wald test of the sex x activity interaction
    subq2_mixed_coefficients.csv   all fixed effects of the main model (estimate, SE, z, p, 95 % CI)
    subq2_mixed_no_height_coefficients.csv   the same without height_cm
    subq2_sex_by_activity.csv      men - women per activity from the interaction, with and without height
    subq2_ols_coefficients.csv, subq2_ols_no_height_coefficients.csv   person-level counter-check
    subq2_height_comparison.csv    sex coefficient with vs. without height, mixed model and OLS
    subq2_residuals.csv            per person: random intercept, mean residual, flags
    subq2_residuals.png            residuals vs fitted, normal QQ plot, random intercepts per person
    subq2_bootstrap.csv            Wald CI vs cluster-bootstrap CI for sex and height, failed resamples
    subq2_bootstrap_draws.csv      sex and height coefficient of every resample (NaN = failed)
    subq2_sensitivity_no_outliers.csv   dropped cells; sex and height with and without them
    subq2_forest.png               sex, height and active days (with and without height) and
                                   men - women per activity (300 dpi); scenario and sensor set only in the CSVs

Usage:
    uv run python scripts/analyze_confounders.py
    uv run python scripts/analyze_confounders.py --results-dir results/real --n-boot 200
"""

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, never open windows

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from patsy.contrasts import Sum  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.stats.outliers_influence import variance_inflation_factor  # noqa: E402

from har_fairness import fairness, plots  # noqa: E402
from har_fairness.config import load_config  # noqa: E402
from har_fairness.load_data import load_participants, load_sessions  # noqa: E402

PREFIX = "subq2"
SESSION_FACTORS = ["scenario", "sensor_set"]
SCENARIO_REF, SENSOR_REF = "SC01", "A"
OLS_FORMULA = "macro_f1 ~ C(sex) + active_days + height_cm"
OLS_FORMULA_NO_HEIGHT = "macro_f1 ~ C(sex) + active_days"
STD_RESID_FLAG = 3.0     # |standardised residual| above this is listed
RANDOM_EFFECT_FLAG = 2.0  # |random intercept| / its SD above this is flagged
OUTLIER_STD_RESID = 3.0  # exploratory sensitivity run: cells above this |standardised residual| are dropped
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 42
BOOTSTRAP_OPTIMIZERS = (("powell",), ("nm",))  # both must agree in every resample
FOREST_TERMS = ("male", "height_cm", "active_days")
# Optimizers tried for the mixed model; the last entry is statsmodels' default chain.
OPTIMIZERS = (("powell",), ("nm",), ("bfgs", "lbfgs", "cg"))
LLF_TOL = 1e-3            # REML log-likelihoods closer than this count as the same optimum
FE_TOL = 1e-4             # largest allowed difference of fixed effects between agreeing optimizers

TERM_LABELS = {
    "male": "sex: men - women (mean over activities)",
    "active_days": "active days (per day)",
    "height_cm": "height (per cm)",
    "scenario_SC02": "scenario SC02 vs SC01",
    "scenario_both": "scenario both vs SC01",
    "sensor_B": "sensor set B vs A",
    "sensor_both": "sensor set both vs A",
    "both_sessions": "sessions in both scenarios and sets (vs SC01, A)",
}


# --- data preparation -------------------------------------------------------------------------

def sessions_in_run(sessions: pd.DataFrame, loso_sessions: pd.DataFrame, per_person: pd.DataFrame) -> pd.DataFrame:
    """Rows of sessions.csv for the sessions that were predicted in the LOSO run.

    loso_sessions (from run_pipeline.py) lists every session with windows in the run. Raises
    ValueError if its windows per person do not add up to n_windows in per_person_f1.csv, or if a
    session of the run is missing from sessions.csv.
    """
    run = loso_sessions[loso_sessions["participant_id"].isin(set(per_person["participant_id"]))]
    counted = run.groupby("participant_id")["n_windows"].sum()
    expected = per_person.set_index("participant_id")["n_windows"]
    diff = counted.reindex(expected.index).fillna(0) - expected
    bad = diff[diff != 0]
    if len(bad):
        details = ", ".join(f"{pid}: {int(counted.get(pid, 0))} vs {int(expected[pid])}" for pid in bad.index)
        raise ValueError(f"loso_sessions.csv does not match n_windows in per_person_f1.csv ({details})")
    missing = sorted(set(run["session_id"]) - set(sessions["session_id"]))
    if missing:
        raise ValueError(f"sessions of the LOSO run missing in sessions.csv: {missing}")
    s = sessions[sessions["session_id"].isin(set(run["session_id"]))].copy()
    wrong_person = s.merge(run[["session_id", "participant_id"]], on="session_id", suffixes=("", "_run"))
    wrong_person = wrong_person[wrong_person["participant_id"] != wrong_person["participant_id_run"]]
    if len(wrong_person):
        raise ValueError(f"participant in sessions.csv differs from the LOSO run: {wrong_person['session_id'].tolist()}")
    return s.reset_index(drop=True)


def person_table(per_person: pd.DataFrame, participants: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    """One row per person: macro_f1, sex, male (0/1), height, active days, scenario, sensor set,
    the session dummies and the sessions used."""
    factors = fairness.person_level_factors(sessions, SESSION_FACTORS)
    used = sessions.groupby("participant_id")["session_id"].agg(lambda x: "+".join(sorted(x))).rename("sessions")
    meta = participants[["participant_id", "sex", "height_cm", "active_days"]]
    persons = (per_person[["participant_id", "macro_f1"]].merge(meta, on="participant_id", how="inner")
               .merge(factors, on="participant_id", how="inner").merge(used, on="participant_id", how="left"))
    missing = sorted(set(per_person["participant_id"]) - set(persons["participant_id"]))
    if missing:
        print(f"[warn] persons without metadata or sessions, left out: {missing}")
    persons["male"] = (persons["sex"] == "male").astype(int)
    persons["scenario_SC02"] = (persons["scenario"] == "SC02").astype(int)
    persons["scenario_both"] = (persons["scenario"] == "both").astype(int)
    persons["sensor_B"] = (persons["sensor_set"] == "B").astype(int)
    persons["sensor_both"] = (persons["sensor_set"] == "both").astype(int)
    return persons.sort_values("participant_id").reset_index(drop=True)


def session_terms(persons: pd.DataFrame) -> tuple[pd.DataFrame, list[str], str]:
    """Session dummies for the models: drops dummies without any person and merges the two
    "both" dummies into `both_sessions` if they are identical. Returns persons, terms, note."""
    persons = persons.copy()
    notes = []
    sc_both, se_both = persons["scenario_both"], persons["sensor_both"]
    if sc_both.sum() > 0 and sc_both.equals(se_both):
        persons["both_sessions"] = sc_both
        who = ", ".join(persons.loc[sc_both == 1, "participant_id"])
        notes.append(f"scenario 'both' and sensor set 'both' are the same persons ({who}): one term both_sessions")
        candidates = ["scenario_SC02", "sensor_B", "both_sessions"]
    else:
        candidates = ["scenario_SC02", "scenario_both", "sensor_B", "sensor_both"]
    terms = []
    for t in candidates:
        if persons[t].nunique() < 2:
            notes.append(f"{t} dropped (no variation)")
        else:
            terms.append(t)
    return persons, terms, "; ".join(notes)


def activity_table(per_activity: pd.DataFrame, persons: pd.DataFrame, exclude: list[str] | tuple[str, ...]) -> pd.DataFrame:
    """One row per person and activity (per-activity F1, mean over seeds) with the person columns."""
    pa = per_activity.loc[~per_activity["activity"].isin(set(exclude)), ["participant_id", "activity", "f1"]]
    data = pa.merge(persons, on="participant_id", how="inner")
    return data.sort_values(["participant_id", "activity"]).reset_index(drop=True)


# --- step 1: correlations and VIF -------------------------------------------------------------

def correlations(persons: pd.DataFrame) -> pd.DataFrame:
    cols = ["male", "height_cm", "active_days", "scenario_SC02", "scenario_both", "sensor_B", "sensor_both"]
    cols = [c for c in cols if persons[c].nunique() > 1]
    return persons[cols].astype(float).corr()


def vif_table(persons: pd.DataFrame, terms: list[str], coding: str) -> pd.DataFrame:
    """VIF of the person-level fixed effects (with intercept). An exactly collinear column gets inf.

    In the mixed model every person has the same activities, so the person-level VIF equals the
    VIF of these columns in the row-level design.
    """
    X = persons[terms].astype(float)
    Z = np.column_stack([np.ones(len(X)), X.to_numpy()])
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, t in enumerate(terms):
            others = np.delete(Z, i + 1, axis=1)
            beta, *_ = np.linalg.lstsq(others, Z[:, i + 1], rcond=None)
            resid = Z[:, i + 1] - others @ beta
            ss_res, ss_tot = float(resid @ resid), float(((Z[:, i + 1] - Z[:, i + 1].mean()) ** 2).sum())
            vif = np.inf if ss_res <= 1e-10 * max(ss_tot, 1e-12) else ss_tot / ss_res
            rows.append({"coding": coding, "term": t, "vif": vif})
    out = pd.DataFrame(rows)
    # cross-check with statsmodels where finite
    finite = np.isfinite(out["vif"])
    if finite.all():
        out["vif_statsmodels"] = [variance_inflation_factor(Z, i + 1) for i in range(len(terms))]
    return out


# --- step 2: models ---------------------------------------------------------------------------

def mixed_formula(terms: list[str], height: bool = True, interaction: bool = True) -> str:
    fixed = ["male * C(activity, Sum)" if interaction else "male + C(activity, Sum)", "active_days"]
    if height:
        fixed.append("height_cm")
    return "f1 ~ " + " + ".join(fixed + terms)


def fit_mixed(data: pd.DataFrame, formula: str, optimizers: tuple[tuple[str, ...], ...] = OPTIMIZERS):
    """Fit the random-intercept model (REML) with several optimizers. Returns (result, info dict).

    statsmodels' default optimizer chain (bfgs, then lbfgs, cg) can stop short of the optimum
    when the person variance is small. Each optimizer in OPTIMIZERS is run; among the fits that
    report convergence the one with the highest REML log-likelihood is kept. The model counts as
    converged only if at least two optimizers converge to the same optimum (log-likelihood within
    LLF_TOL and fixed effects within FE_TOL), which guards against a single spurious stop.
    """
    model = smf.mixedlm(formula, data, groups=data["participant_id"])
    fits = []
    for method in optimizers:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                r = model.fit(reml=True, method=list(method))
            except (np.linalg.LinAlgError, ValueError) as err:
                fits.append({"method": "+".join(method), "result": None, "converged": False, "llf": -np.inf,
                             "warnings": [f"{type(err).__name__}: {err}"]})
                continue
        fits.append({"method": "+".join(method), "result": r, "converged": bool(r.converged), "llf": float(r.llf),
                     "warnings": sorted({f"{w.category.__name__}: {w.message}" for w in caught})})
    ok = [f for f in fits if f["converged"]]
    best = max(ok or [f for f in fits if f["result"] is not None], key=lambda f: f["llf"])
    result = best["result"]
    agree = [f for f in ok if abs(f["llf"] - best["llf"]) < LLF_TOL
             and np.max(np.abs(f["result"].fe_params - result.fe_params)) < FE_TOL]
    group_var = float(result.cov_re.iloc[0, 0])
    info = {
        "formula": formula, "n_obs": int(result.nobs), "n_persons": int(data["participant_id"].nunique()),
        "converged": len(agree) >= 2, "optimizer_used": best["method"],
        "optimizers_converged": ", ".join(f"{f['method']} (llf {f['llf']:.4f})" for f in ok),
        "optimizers_failed": ", ".join(f["method"] for f in fits if not f["converged"]),
        "optimizers_agreeing": ", ".join(f["method"] for f in agree),
        "warnings": " | ".join(best["warnings"]), "person_variance": group_var,
        "residual_variance": float(result.scale),
        "icc": group_var / (group_var + float(result.scale)) if group_var + result.scale > 0 else np.nan,
        "boundary": group_var < 1e-8, "log_likelihood_reml": float(result.llf),
    }
    return result, info


def fit_main(data: pd.DataFrame, terms: list[str], height: bool = True):
    """Fit the logged model; if it does not converge, drop the interaction. Returns result, info."""
    result, info = fit_mixed(data, mixed_formula(terms, height=height))
    info["simplified"] = ""
    if not info["converged"]:
        print(f"[warn] mixed model did not converge (converged: {info['optimizers_converged'] or 'none'}); "
              "dropping sex x activity")
        result, info = fit_mixed(data, mixed_formula(terms, height=height, interaction=False))
        info["simplified"] = "interaction sex x activity dropped because the full model did not converge"
    return result, info


def coefficient_table(result, model: str) -> pd.DataFrame:
    """Fixed effects with SE, z/t, p and 95 % CI (statsmodels Wald CIs)."""
    names = list(result.fe_params.index) if hasattr(result, "fe_params") else list(result.params.index)
    ci = result.conf_int().loc[names]
    stat = result.tvalues.loc[names]
    return pd.DataFrame({
        "model": model, "term": names, "label": [TERM_LABELS.get(n, n) for n in names],
        "estimate": result.params.loc[names].values, "std_error": result.bse.loc[names].values,
        "statistic": stat.values, "p_value": result.pvalues.loc[names].values,
        "ci_low": ci[0].values, "ci_high": ci[1].values,
    })


def sex_by_activity(result, activities: list[str], model: str) -> pd.DataFrame:
    """Men - women per activity from male + the male x activity interaction (sum coding).

    Linear contrast L'b with Wald 95 % CI; without the interaction every activity gets the
    common sex coefficient.
    """
    fe = result.fe_params
    cov = result.cov_params().loc[fe.index, fe.index].to_numpy()
    levels = sorted(activities)
    coding = Sum().code_without_intercept(levels).matrix  # rows: levels, cols: S.<level> for all but last
    inter_names = [f"male:C(activity, Sum)[S.{lv}]" for lv in levels[:-1]]
    has_interaction = all(n in fe.index for n in inter_names)
    z = stats.norm.ppf(0.975)
    rows = []
    for i, act in enumerate(levels):
        L = pd.Series(0.0, index=fe.index)
        L["male"] = 1.0
        if has_interaction:
            for j, n in enumerate(inter_names):
                L[n] = coding[i, j]
        est = float(L.to_numpy() @ fe.to_numpy())
        se = float(np.sqrt(L.to_numpy() @ cov @ L.to_numpy()))
        rows.append({"model": model, "activity": act, "men_minus_women": est, "std_error": se,
                     "ci_low": est - z * se, "ci_high": est + z * se,
                     "p_value": float(2 * stats.norm.sf(abs(est / se))) if se > 0 else np.nan,
                     "from_interaction": has_interaction})
    return pd.DataFrame(rows)


def interaction_test(result) -> dict:
    """Joint Wald test that all male x activity terms are 0 (men - women equal for every activity)."""
    fe = result.fe_params
    names = [n for n in fe.index if n.startswith("male:")]
    if not names:
        return {"interaction_wald_chi2": np.nan, "interaction_df": 0, "interaction_p": np.nan}
    b = fe.loc[names].to_numpy()
    V = result.cov_params().loc[names, names].to_numpy()
    chi2 = float(b @ np.linalg.solve(V, b))
    return {"interaction_wald_chi2": chi2, "interaction_df": len(names),
            "interaction_p": float(stats.chi2.sf(chi2, len(names)))}


def sex_row(table: pd.DataFrame, term: str) -> pd.Series:
    return table.set_index("term").loc[term]


def height_comparison(pairs: dict[str, tuple[pd.DataFrame, pd.DataFrame, str]]) -> pd.DataFrame:
    """Sex coefficient with vs without height for each model."""
    rows = []
    for model, (with_h, without_h, term) in pairs.items():
        a, b = sex_row(with_h, term), sex_row(without_h, term)
        rows.append({
            "model": model, "sex_term": term,
            "sex_with_height": a["estimate"], "ci_low_with_height": a["ci_low"], "ci_high_with_height": a["ci_high"],
            "p_with_height": a["p_value"],
            "sex_without_height": b["estimate"], "ci_low_without_height": b["ci_low"],
            "ci_high_without_height": b["ci_high"], "p_without_height": b["p_value"],
            "change_without_minus_with": b["estimate"] - a["estimate"],
            "height_estimate": sex_row(with_h, "height_cm")["estimate"],
            "height_ci_low": sex_row(with_h, "height_cm")["ci_low"],
            "height_ci_high": sex_row(with_h, "height_cm")["ci_high"],
        })
    return pd.DataFrame(rows)


def residual_check(result, data: pd.DataFrame) -> pd.DataFrame:
    """Per person: random intercept (BLUP), mean residual, largest |standardised residual|, flags."""
    d = data[["participant_id", "activity", "f1"]].copy()
    d["fitted"] = np.asarray(result.fittedvalues)
    d["resid"] = np.asarray(result.resid)
    d["std_resid"] = d["resid"] / np.sqrt(result.scale)
    re = pd.Series({k: float(v.iloc[0]) for k, v in result.random_effects.items()}, name="random_intercept")
    sd_re = np.sqrt(float(result.cov_re.iloc[0, 0]))
    g = d.groupby("participant_id")
    out = pd.DataFrame({
        "mean_resid": g["resid"].mean(),
        "max_abs_std_resid": g["std_resid"].apply(lambda x: x.abs().max()),
        "activity_of_max": g.apply(lambda x: x.loc[x["std_resid"].abs().idxmax(), "activity"], include_groups=False),
    }).join(re)
    out["random_intercept_z"] = out["random_intercept"] / sd_re if sd_re > 0 else np.nan
    out["flag"] = np.where(
        (out["max_abs_std_resid"] > STD_RESID_FLAG) | (out["random_intercept_z"].abs() > RANDOM_EFFECT_FLAG), "check", "")
    return out.reset_index(names="participant_id"), d


# --- robustness checks ------------------------------------------------------------------------

def resample_persons(rows: pd.DataFrame, persons: pd.DataFrame, rng: np.random.Generator,
                     exclude: list[str] | tuple[str, ...] = ()) -> tuple[pd.DataFrame, list[str]]:
    """One cluster-bootstrap sample: persons drawn with replacement, each copy a separate person
    (P04#0, P04#3, ...) so that mixedlm gives every copy its own random intercept. Session terms
    are rebuilt for the sample. Returns the model data and the session terms."""
    pids = persons["participant_id"].to_numpy()
    drawn = rng.choice(pids, size=len(pids), replace=True)
    p_parts, r_parts = [], []
    for k, pid in enumerate(drawn):
        new_id = f"{pid}#{k}"
        p_parts.append(persons[persons["participant_id"] == pid].assign(participant_id=new_id))
        r_parts.append(rows[rows["participant_id"] == pid].assign(participant_id=new_id))
    p_b = pd.concat(p_parts, ignore_index=True).drop(columns="both_sessions", errors="ignore")
    p_b, terms, _ = session_terms(p_b)
    return activity_table(pd.concat(r_parts, ignore_index=True), p_b, exclude), terms


def cluster_bootstrap(rows: pd.DataFrame, persons: pd.DataFrame, n_boot: int = BOOTSTRAP_REPS,
                      seed: int = BOOTSTRAP_SEED, exclude: list[str] | tuple[str, ...] = ()) -> pd.DataFrame:
    """Sex and height coefficients of the main model (with height) in n_boot person resamples.

    A resample counts as converged only if Powell and Nelder-Mead reach the same optimum
    (fit_mixed with BOOTSTRAP_OPTIMIZERS); failed resamples get NaN and the reason.
    """
    rng = np.random.default_rng(seed)
    draws = []
    for b in range(n_boot):
        data_b, terms_b = resample_persons(rows, persons, rng, exclude)
        row = {"resample": b, "n_distinct_persons": data_b["participant_id"].str.split("#").str[0].nunique(),
               "session_terms": " + ".join(terms_b), "male": np.nan, "height_cm": np.nan, "converged": False,
               "reason": ""}
        if data_b["male"].nunique() < 2:
            row["reason"] = "only one sex drawn"
            draws.append(row)
            continue
        try:
            res, info = fit_mixed(data_b, mixed_formula(terms_b), optimizers=BOOTSTRAP_OPTIMIZERS)
        except Exception as err:  # noqa: BLE001  (any fitting error counts as a failed resample)
            row["reason"] = f"{type(err).__name__}: {err}"[:200]
            draws.append(row)
            continue
        if info["converged"]:
            row.update(male=float(res.fe_params["male"]), height_cm=float(res.fe_params["height_cm"]), converged=True)
        else:
            row["reason"] = "Powell and Nelder-Mead did not reach the same optimum"
        draws.append(row)
        if (b + 1) % 200 == 0:
            print(f"  bootstrap {b + 1}/{n_boot}")
    return pd.DataFrame(draws)


def bootstrap_summary(draws: pd.DataFrame, coefs_main: pd.DataFrame) -> pd.DataFrame:
    """Wald CI of the main model next to the percentile 95 % CI of the converged resamples."""
    ok = draws[draws["converged"]]
    main = coefs_main.set_index("term")
    rows = []
    for term in ("male", "height_cm"):
        v = ok[term].to_numpy(dtype=float)
        rows.append({
            "term": term, "label": TERM_LABELS[term], "estimate": main.loc[term, "estimate"],
            "wald_ci_low": main.loc[term, "ci_low"], "wald_ci_high": main.loc[term, "ci_high"],
            "boot_ci_low": float(np.percentile(v, 2.5)) if len(v) else np.nan,
            "boot_ci_high": float(np.percentile(v, 97.5)) if len(v) else np.nan,
            "boot_se": float(np.std(v, ddof=1)) if len(v) > 1 else np.nan,
            "boot_median": float(np.median(v)) if len(v) else np.nan,
            "n_resamples": len(draws), "n_converged": len(ok), "n_failed": len(draws) - len(ok),
        })
    return pd.DataFrame(rows)


def outlier_sensitivity(result, data: pd.DataFrame, terms: list[str], coefs: pd.DataFrame,
                        threshold: float = OUTLIER_STD_RESID) -> pd.DataFrame:
    """Exploratory: drop cells with |standardised residual| > threshold in the main model and refit
    the mixed models with and without height. One row per model and subset."""
    std_resid = np.asarray(result.resid) / np.sqrt(result.scale)
    drop = np.abs(std_resid) > threshold
    cells = data.loc[drop, ["participant_id", "activity", "f1"]].assign(std_resid=std_resid[drop])
    dropped = "; ".join(f"{r.participant_id} {r.activity} (F1 {r.f1:.2f}, z {r.std_resid:.1f})"
                        for r in cells.itertuples())
    rows = []
    for height, model in ((True, "mixed"), (False, "mixed_no_height")):
        base = coefs[coefs["model"] == model].set_index("term")
        fits = [("all_cells", base, len(data), "")]
        if drop.any():
            res, info = fit_main(data.loc[~drop].reset_index(drop=True), terms, height=height)
            fits.append(("without_outlier_cells", coefficient_table(res, model).set_index("term"),
                         int((~drop).sum()), info["simplified"]))
        for subset, tab, n, simplified in fits:
            row = {"model": model, "subset": subset, "n_cells": n, "threshold_abs_std_resid": threshold,
                   "dropped_cells": dropped if subset != "all_cells" else "", "simplified": simplified}
            for term in ("male", "height_cm"):
                if term in tab.index:
                    row.update({f"{term}_estimate": tab.loc[term, "estimate"], f"{term}_ci_low": tab.loc[term, "ci_low"],
                                f"{term}_ci_high": tab.loc[term, "ci_high"], f"{term}_p": tab.loc[term, "p_value"]})
            rows.append(row)
    return pd.DataFrame(rows)


# --- figures ----------------------------------------------------------------------------------

def plot_residuals(rows: pd.DataFrame, persons: pd.DataFrame, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    ax.scatter(rows["fitted"], rows["resid"], s=14, color=plots.GROUP_COLORS[0], alpha=0.7)
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.set_xlabel("fitted F1")
    ax.set_ylabel("residual")
    ax.set_title("Residuals vs fitted", loc="left")
    (osm, osr), (slope, intercept, _) = stats.probplot(rows["std_resid"], dist="norm")
    axes[1].scatter(osm, osr, s=12, color=plots.GROUP_COLORS[0], alpha=0.7)
    axes[1].plot(osm, slope * np.asarray(osm) + intercept, color="#666666", linewidth=0.8)
    axes[1].set_xlabel("normal quantile")
    axes[1].set_ylabel("standardised residual")
    axes[1].set_title("Normal QQ plot", loc="left")
    p = persons.sort_values("random_intercept")
    colors = [plots.GROUP_COLORS[1] if f else plots.GROUP_COLORS[0] for f in p["flag"]]
    axes[2].barh(p["participant_id"], p["random_intercept"], color=colors)
    axes[2].axvline(0, color="#666666", linewidth=0.8)
    axes[2].set_xlabel("random intercept (F1)")
    axes[2].set_title("Persons (orange = check)", loc="left")
    axes[2].tick_params(axis="y", labelsize=7)
    for a in axes:
        plots._style(a)
    return plots._save(fig, out_path, dpi=150)


def plot_forest(coefs: pd.DataFrame, by_activity: pd.DataFrame, out_path: Path, note: str) -> Path:
    """Left: sex, height and active days with and without height. Right: men - women per activity.

    Scenario and sensor set are in the model but only reported in the CSV tables.
    """
    order = [t for t in FOREST_TERMS if t in set(coefs["term"])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1]})
    models = [("mixed", "with height", plots.GROUP_COLORS[0], "o", -0.12),
              ("mixed_no_height", "without height", plots.GROUP_COLORS[1], "s", 0.12)]
    for model, label, color, marker, offset in models:
        sub = coefs[coefs["model"] == model].set_index("term")
        ys, xs, lo, hi = [], [], [], []
        for i, t in enumerate(order):
            if t not in sub.index:
                continue
            scale = 10.0 if t == "height_cm" else 1.0  # height per 10 cm for readability
            ys.append(len(order) - 1 - i + offset)
            xs.append(sub.loc[t, "estimate"] * scale)
            lo.append(sub.loc[t, "ci_low"] * scale)
            hi.append(sub.loc[t, "ci_high"] * scale)
        xs, lo, hi = map(np.asarray, (xs, lo, hi))
        ax1.errorbar(xs, ys, xerr=[xs - lo, hi - xs], fmt=marker, color=color, ecolor=color, capsize=3,
                     markersize=6, linewidth=1.4, label=label)
    labels = [TERM_LABELS.get(t, t).replace("(per cm)", "(per 10 cm)") for t in order]
    ax1.set_yticks(range(len(order) - 1, -1, -1), labels)
    ax1.axvline(0, color="#666666", linewidth=0.9)
    ax1.set_xlabel("effect on per-activity F1 (95 % CI)")
    ax1.set_title("Mixed model: sex, height, activity level", loc="left")
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax1.grid(axis="x", color=plots.GRID, linewidth=0.8)

    b = by_activity[by_activity["model"] == "mixed"].sort_values("men_minus_women")
    y = np.arange(len(b))
    ax2.errorbar(b["men_minus_women"], y, xerr=[b["men_minus_women"] - b["ci_low"], b["ci_high"] - b["men_minus_women"]],
                 fmt="o", color=plots.GROUP_COLORS[0], capsize=3, markersize=6, linewidth=1.4)
    ax2.set_yticks(y, b["activity"])
    ax2.axvline(0, color="#666666", linewidth=0.9)
    ax2.set_xlabel("men - women, F1 (95 % CI)")
    ax2.set_title("Men - women per activity (adjusted)", loc="left")
    ax2.grid(axis="x", color=plots.GRID, linewidth=0.8)
    for a in (ax1, ax2):
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.text(0.01, 0.01, plots._wrap(note, fig), fontsize=8, color=plots.TEXT, va="bottom")
    return plots._save(fig, out_path, dpi=300, bottom_margin=0.13)


# --- run --------------------------------------------------------------------------------------

def run(config: Path | None = None, results_dir: Path | None = None, participants_path: Path | None = None,
        sessions_path: Path | None = None, n_boot: int = BOOTSTRAP_REPS) -> dict:
    cfg = load_config(config)
    results_dir = Path(results_dir or Path(cfg["results_dir"]) / "real")
    participants = load_participants(participants_path or cfg["metadata_path"])
    sessions = load_sessions(sessions_path or Path(cfg["metadata_path"]).with_name("sessions.csv"))
    per_person = pd.read_csv(results_dir / "per_person_f1.csv")
    per_activity = pd.read_csv(results_dir / "per_person_activity_f1.csv")
    ls_path = results_dir / "loso_sessions.csv"
    if not ls_path.is_file():
        raise ValueError(f"{ls_path} not found: it is written by run_pipeline.py together with per_person_f1.csv")
    loso = pd.read_csv(ls_path)
    little_data = list(cfg.get("macro_f1_excluded_activities") or [])

    used = sessions_in_run(sessions, loso, per_person)
    persons = person_table(per_person, participants, used)
    persons, terms, coding_note = session_terms(persons)
    data = activity_table(per_activity, persons, little_data)
    activities = sorted(data["activity"].unique())
    print(f"{len(persons)} persons, {len(data)} person x activity rows, activities: {activities}")
    if coding_note:
        print(f"[note] {coding_note}")

    # Step 1: correlations and VIF
    corr = correlations(persons)
    corr.to_csv(results_dir / f"{PREFIX}_correlations.csv")
    logged = ["male", "active_days", "height_cm", "scenario_SC02", "scenario_both", "sensor_B", "sensor_both"]
    logged = [t for t in logged if persons[t].nunique() > 1]
    vif = pd.concat([vif_table(persons, logged, "as_logged"),
                     vif_table(persons, ["male", "active_days", "height_cm", *terms], "used")], ignore_index=True)
    vif.to_csv(results_dir / f"{PREFIX}_vif.csv", index=False)
    high = vif[(vif["coding"] == "used") & (vif["vif"] > 5)]
    if len(high):
        print(f"[warn] VIF > 5 in the model as used: {high['term'].tolist()}")

    # Step 2: mixed models, with and without height
    res_main, info_main = fit_main(data, terms, height=True)
    res_noh, info_noh = fit_main(data, terms, height=False)
    coefs = pd.concat([coefficient_table(res_main, "mixed"), coefficient_table(res_noh, "mixed_no_height")],
                      ignore_index=True)
    coefs[coefs["model"] == "mixed"].to_csv(results_dir / f"{PREFIX}_mixed_coefficients.csv", index=False)
    coefs[coefs["model"] == "mixed_no_height"].to_csv(
        results_dir / f"{PREFIX}_mixed_no_height_coefficients.csv", index=False)
    by_act = pd.concat([sex_by_activity(res_main, activities, "mixed"),
                        sex_by_activity(res_noh, activities, "mixed_no_height")], ignore_index=True)
    by_act.to_csv(results_dir / f"{PREFIX}_sex_by_activity.csv", index=False)

    # Counter-check: person-level OLS
    ols_h, ols_noh = fairness.fit_ols(persons, OLS_FORMULA), fairness.fit_ols(persons, OLS_FORMULA_NO_HEIGHT)
    ols_tab = coefficient_table(ols_h, "ols")
    ols_noh_tab = coefficient_table(ols_noh, "ols_no_height")
    ols_tab.to_csv(results_dir / f"{PREFIX}_ols_coefficients.csv", index=False)
    ols_noh_tab.to_csv(results_dir / f"{PREFIX}_ols_no_height_coefficients.csv", index=False)

    comparison = height_comparison({
        "mixed": (coefs[coefs["model"] == "mixed"], coefs[coefs["model"] == "mixed_no_height"], "male"),
        "ols": (ols_tab, ols_noh_tab, "C(sex)[T.male]"),
    })
    comparison.to_csv(results_dir / f"{PREFIX}_height_comparison.csv", index=False)

    info = pd.DataFrame([
        {"model": "mixed", **info_main, **interaction_test(res_main), "session_coding": coding_note},
        {"model": "mixed_no_height", **info_noh, **interaction_test(res_noh), "session_coding": coding_note},
        {"model": "ols", "formula": OLS_FORMULA, "n_obs": int(ols_h.nobs), "n_persons": int(ols_h.nobs),
         "converged": True, "r_squared": ols_h.rsquared},
        {"model": "ols_no_height", "formula": OLS_FORMULA_NO_HEIGHT, "n_obs": int(ols_noh.nobs),
         "n_persons": int(ols_noh.nobs), "converged": True, "r_squared": ols_noh.rsquared},
    ])
    info.to_csv(results_dir / f"{PREFIX}_model_info.csv", index=False)

    # Residuals of the main model
    person_resid, row_resid = residual_check(res_main, data)
    person_resid.to_csv(results_dir / f"{PREFIX}_residuals.csv", index=False)
    plot_residuals(row_resid, person_resid, results_dir / f"{PREFIX}_residuals.png")

    persons.to_csv(results_dir / f"{PREFIX}_persons.csv", index=False)

    # Exploratory: without cells with |standardised residual| > 3
    sens = outlier_sensitivity(res_main, data, terms, coefs)
    sens.to_csv(results_dir / f"{PREFIX}_sensitivity_no_outliers.csv", index=False)

    # Robustness: cluster bootstrap of the sex and height coefficients
    boot = None
    if n_boot > 0:
        print(f"cluster bootstrap: {n_boot} resamples of persons (seed {BOOTSTRAP_SEED}) ...")
        draws = cluster_bootstrap(data[["participant_id", "activity", "f1"]], persons, n_boot=n_boot,
                                  exclude=little_data)
        draws.to_csv(results_dir / f"{PREFIX}_bootstrap_draws.csv", index=False)
        boot = bootstrap_summary(draws, coefs[coefs["model"] == "mixed"])
        boot.to_csv(results_dir / f"{PREFIX}_bootstrap.csv", index=False)
    note = (f"Linear mixed model on per-activity F1 ({len(activities)} activities, {len(persons)} persons, "
            "random intercept per person); men - women averaged over activities (sum coding). "
            "Also adjusted for scenario and sensor set (not shown). Wald 95 % CIs. "
            "Existing LOSO results, no retraining.")
    plot_forest(coefs, by_act, results_dir / f"{PREFIX}_forest.png", note)

    print(f"\nmixed model: converged={info_main['converged']} {info_main['simplified']}")
    print(coefs[coefs["model"] == "mixed"].query("~term.str.contains('activity')", engine="python")
          [["term", "estimate", "ci_low", "ci_high", "p_value"]].to_string(index=False))
    print("\n" + comparison.to_string(index=False))
    print("\n" + sens.to_string(index=False))
    if boot is not None:
        print("\n" + boot.to_string(index=False))
    print(f"\nWrote {PREFIX}_* to {results_dir}")
    return {"persons": persons, "data": data, "coefs": coefs, "by_activity": by_act, "comparison": comparison,
            "info": info, "vif": vif, "corr": corr, "residuals": person_resid, "ols": ols_tab,
            "sensitivity": sens, "bootstrap": boot}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="path to config.yaml")
    parser.add_argument("--results-dir", type=Path, default=None, help="results folder (default: results/real)")
    parser.add_argument("--participants", type=Path, default=None, help="participants.csv (default: from config)")
    parser.add_argument("--sessions", type=Path, default=None, help="sessions.csv (default: next to participants.csv)")
    parser.add_argument("--n-boot", type=int, default=BOOTSTRAP_REPS,
                        help=f"cluster-bootstrap resamples (default {BOOTSTRAP_REPS}; 0 = skip)")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        run(args.config, args.results_dir, args.participants, args.sessions, args.n_boot)
    except ValueError as err:
        raise SystemExit(f"[error] {err}") from err


if __name__ == "__main__":
    main()
