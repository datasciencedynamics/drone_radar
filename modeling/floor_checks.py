"""Does the noise-floor signal come from the target or from the recording?

Each segment covers five range cells with the target in the middle one. A real
rotor signature should be strongest in the middle cell and fade in the outer
cells. A difference in receiver gain, scaling or site shows up in all five.

Run from the repository root:
    python modeling/floor_checks.py --data data/raw/data_SAAB_SIRS_77GHz_FMCW.npy
Each table is printed and saved as a CSV in --out.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from audit_checks import (
    BIRDS,
    DRONES,
    auc_row,
    features,
    grouped_scores,
    power_spectrum,
    xgb,
)

COLS = ["noise_floor_db", "peak_db", "snr_db", "sideband_frac"]


def load_cells(path):
    """One row per segment; the four measures for each range cell."""
    data = np.load(path, allow_pickle=True)
    frames = []
    for idx, row in enumerate(data):
        X = np.asarray(row[1])
        parts = {}
        for c in range(5):
            f = features(power_spectrum(X[256 * c : 256 * (c + 1), :]))
            f["peak_db"] = f["snr_db"] + f["noise_floor_db"]
            for col in COLS:
                parts[f"{col}_{c + 1}"] = f[col]
            if c == 2:
                parts["abs_speed"] = f["speed"].abs()
        d = pd.DataFrame(parts)
        d["range_m"] = np.asarray(row[2]).ravel()
        d["label"], d["measurement"] = str(np.asarray(row[0]).squeeze()), idx
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data/raw/data_SAAB_SIRS_77GHz_FMCW.npy")
    ap.add_argument("--out", default="models/eval/audit")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def report(name, table):
        print(f"\n== {name} ==\n{table.round(3).to_string(index=False)}", flush=True)
        table.to_csv(out / f"{name}.csv", index=False)

    everything = load_cells(args.data)

    # Typical level per target type, including humans and the corner reflector
    by_label = everything.groupby("label").agg(
        recordings=("measurement", "nunique"),
        range_m=("range_m", "median"),
        **{f"floor_{c}": (f"noise_floor_db_{c}", "median") for c in range(1, 6)},
        peak_3=("peak_db_3", "median"),
        sideband_frac_1=("sideband_frac_1", "median"),
        sideband_frac_3=("sideband_frac_3", "median"),
        sideband_frac_5=("sideband_frac_5", "median"),
    )
    report("floor_by_label", by_label.sort_values("floor_3").reset_index())

    # Moving drones vs. birds, one measure and one range cell at a time.
    # AUC below 0.5 means the measure is lower for drones.
    df = everything[everything["label"].isin(DRONES + BIRDS)]
    df = df[df["label"].isin(BIRDS) | (df["abs_speed"] >= 0.5)].reset_index(drop=True)
    y = df["label"].isin(DRONES).astype(int).to_numpy()
    g = df["measurement"].to_numpy()
    report(
        "cells",
        pd.DataFrame(
            [
                {
                    "measure": col,
                    "range_cell": c,
                    **auc_row(y, df[f"{col}_{c}"].to_numpy(), g, args.n_boot),
                }
                for col in COLS
                for c in range(1, 6)
            ]
        ),
    )

    # Models that only see the outer cells, or only level-free features
    sets = {
        "outer cells, floor level": ["noise_floor_db_1", "noise_floor_db_5"],
        "outer cells, sideband_frac": ["sideband_frac_1", "sideband_frac_5"],
        "middle cell, floor level": ["noise_floor_db_3"],
        "middle cell, sideband_frac": ["sideband_frac_3"],
    }
    rows = []
    for name, cols in sets.items():
        p = grouped_scores(xgb, df[cols].to_numpy(), y, g)
        rows.append({"model_input": name, **auc_row(y, p, g, args.n_boot)})
    report("outer_vs_middle", pd.DataFrame(rows))

    # One value per recording: a level set by the setup barely moves within one
    df["cls"] = np.where(y == 1, "drone", "bird")
    rows = []
    for cls, d in df.groupby("cls"):
        by_rec = d.groupby("measurement")["noise_floor_db_3"]
        rows.append(
            {
                "class": cls,
                "recordings": d["measurement"].nunique(),
                "floor_sd_between_recordings": by_rec.median().std(),
                "floor_sd_within_recording": by_rec.std().median(),
                "floor_range_spearman": d["noise_floor_db_3"].corr(
                    d["range_m"], method="spearman"
                ),
                "floor_sideband_spearman": d["noise_floor_db_3"].corr(
                    d["sideband_frac_3"], method="spearman"
                ),
            }
        )
    report("floor_by_recording", pd.DataFrame(rows))
    print(f"\nSaved tables to {out}")


if __name__ == "__main__":
    main()
