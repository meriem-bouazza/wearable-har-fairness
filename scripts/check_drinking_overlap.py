"""Check how drinking and sitting labels overlap in time (#5, #16).

drinking happens while seated, so drinking segments can lie inside sitting segments. This
script reports, for the loaded trials and the current config: how many drinking segments lie
inside a sitting segment, how many sitting windows overlap or touch a drinking segment, and
the same per person. Writes segments_sync_time.csv, sit_drink_windows.csv and
per_person_sit_drink.csv.

    uv run python scripts/check_drinking_overlap.py
    uv run python scripts/check_drinking_overlap.py --out results/drinking_overlap
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from har_fairness.config import load_config  # noqa: E402
from har_fairness.load_data import find_trials, load_all_recordings  # noqa: E402
from har_fairness.windowing import window_recordings  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", default=None, help="output folder (default: <results_dir>/drinking_overlap)")
args = parser.parse_args()
cfg = load_config()
out = Path(args.out or Path(cfg["results_dir"]) / "drinking_overlap")
out.mkdir(parents=True, exist_ok=True)
recs = load_all_recordings(cfg)
windows, meta, channels = window_recordings(recs, cfg)
offset = {r["trial_id"]: r["sync_offset_s"] for r in recs}
dirs = {tid: d for d, tid in find_trials(cfg["raw_data_dir"])}

segs = []
for tid in offset:
    lab = pd.read_csv(Path(dirs[tid]) / f"{tid}_labels.csv")
    lab = lab[(lab["type"] == "activity") & lab["label"].isin(["sitting", "drinking"])].copy()
    lab["start"] = lab["start_s"] - offset[tid]
    lab["end"] = lab["end_s"] - offset[tid]
    lab["trial_id"] = tid
    segs.append(lab[["trial_id", "label", "start", "end"]])
segs = pd.concat(segs, ignore_index=True)
segs.to_csv(out / "segments_sync_time.csv", index=False)

def overlap_s(ws, we, ranges):
    return sum(max(0.0, min(we, e) - max(ws, s)) for s, e in ranges)

rows = []
for i, w in meta[meta["label"].isin(["sitting", "drinking"])].iterrows():
    t = segs[segs["trial_id"] == w["trial_id"]]
    drink = list(zip(t.loc[t.label == "drinking", "start"], t.loc[t.label == "drinking", "end"]))
    sit = list(zip(t.loc[t.label == "sitting", "start"], t.loc[t.label == "sitting", "end"]))
    ws, we = w["start_s"], w["end_s"]
    gap = min([max(s - we, ws - e, 0.0) for s, e in drink], default=np.inf)
    # the sitting segment that contains this window's centre
    mid = (ws + we) / 2
    host = [(s, e) for s, e in sit if s <= mid < e]
    host_has_drink = any(any(ds >= s and de <= e for ds, de in drink) for s, e in host)
    rows.append({
        "idx": i, "participant_id": w["participant_id"], "trial_id": w["trial_id"], "label": w["label"],
        "start_s": ws, "end_s": we,
        "drink_overlap_s": overlap_s(ws, we, drink),
        "gap_to_drinking_s": gap,
        "sit_overlap_s": overlap_s(ws, we, sit),
        "in_sitting_bout_with_drinking": host_has_drink,
    })
w = pd.DataFrame(rows)
w.to_csv(out / "sit_drink_windows.csv", index=False)

# drinking segments: inside a sitting segment?
d = segs[segs.label == "drinking"]
inside = []
for _, r in d.iterrows():
    t = segs[(segs.trial_id == r.trial_id) & (segs.label == "sitting")]
    inside.append(bool(((t.start <= r.start) & (t.end >= r.end)).any()))
print(f"drinking segments (loaded trials): {len(d)}, inside a sitting segment: {sum(inside)}")
s_seg = segs[segs.label == "sitting"]
print(f"sitting segments: {len(s_seg)}, with a drinking segment inside: "
      f"{sum(((d.trial_id == r.trial_id) & (d.start >= r.start) & (d.end <= r.end)).any() for _, r in s_seg.iterrows())}")

sit = w[w.label == "sitting"]
drk = w[w.label == "drinking"]
print(f"\nsitting windows: {len(sit)}")
print(f"  overlapping a drinking segment (> 0 s): {(sit.drink_overlap_s > 0).sum()}")
print(f"  gap to drinking <= 2 s (directly next to it): {(sit.gap_to_drinking_s <= 2.0).sum()}")
print(f"  in a sitting bout that contains drinking: {sit.in_sitting_bout_with_drinking.sum()}")
print(f"\ndrinking windows: {len(drk)}")
print(f"  fully inside a sitting segment: {(drk.sit_overlap_s >= drk.end_s - drk.start_s - 1e-9).sum()}")
print(f"  partly inside: {((drk.sit_overlap_s > 0) & (drk.sit_overlap_s < drk.end_s - drk.start_s - 1e-9)).sum()}")
print(f"  outside any sitting segment: {(drk.sit_overlap_s == 0).sum()}")

per = pd.DataFrame({
    "sitting_windows": sit.groupby("participant_id").size(),
    "sit_overlap_drinking": sit[sit.drink_overlap_s > 0].groupby("participant_id").size(),
    "sit_within_2s_of_drinking": sit[sit.gap_to_drinking_s <= 2.0].groupby("participant_id").size(),
    "sit_in_bout_with_drinking": sit[sit.in_sitting_bout_with_drinking].groupby("participant_id").size(),
    "drinking_windows": drk.groupby("participant_id").size(),
    "drinking_inside_sitting": drk[drk.sit_overlap_s >= drk.end_s - drk.start_s - 1e-9].groupby("participant_id").size(),
}).fillna(0).astype(int)
per.to_csv(out / "per_person_sit_drink.csv")
print("\n" + per.to_string())
print("\nsitting gap to drinking (s), windows with gap <= 4 s:")
print(sit.loc[sit.gap_to_drinking_s <= 4, "gap_to_drinking_s"].round(2).value_counts().sort_index().to_string())
