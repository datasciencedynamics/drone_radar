"""Stress tests for the leakage and shortcut findings in 01_explore.ipynb.

Feature definitions match Step 9 of the notebook. The script reports:

1. duplicates:  byte-identical segments, and recordings linked by them
2. baseline:    the Step 11 table, with recording-level bootstrap intervals
3. split:       released split vs. held-out recordings, on the same test segments
4. drone_types: the same comparison for telling the six drone types apart
5. noise:       noise-floor shortcut checks for sideband_frac
6. lodo:        leave-one-drone-out

Run from the repository root:
    python modeling/audit_checks.py --data data/raw/data_SAAB_SIRS_77GHz_FMCW.npy
Each table is printed and saved as a CSV in --out.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

PRF, N = 17_000, 256
WAVELENGTH = 3e8 / 77e9
WINDOW = np.hanning(N)
FREQS = np.fft.fftshift(np.fft.fftfreq(N, d=1 / PRF))
EPS = 1e-12
BODY_HALF_WIDTH, CLUTTER_HALF_WIDTH, STRONG_DB = 3, 2, 6
DRONES = ["D1", "D2", "D3", "D4", "D5", "D6"]
BIRDS = [
    "seagull",
    "black-headed gull",
    "seagull and black-headed gull",
    "heron",
    "pigeon",
    "raven",
]
FEATURES = {
    "shortcut": ["abs_speed", "range_m"],
    "spectral": ["sideband_frac", "sideband_db", "asymmetry_db"],
    "all": [
        "abs_speed",
        "range_m",
        "sideband_frac",
        "sideband_db",
        "asymmetry_db",
        "snr_db",
    ],
}


def power_spectrum(center):
    """Windowed Doppler power spectrum, shape (256, n_segments)."""
    spec = np.fft.fft(center * WINDOW[:, None], axis=0)
    return np.abs(np.fft.fftshift(spec, axes=0)) ** 2


def features(P):
    """Step 9 features from a power spectrum."""
    bins = np.arange(N)[:, None]
    k0 = np.argmax(P, axis=0)
    dist = bins - k0[None, :]
    body = np.abs(dist) <= BODY_HALF_WIDTH
    side = ~body & (np.abs(bins - N // 2) > CLUTTER_HALF_WIDTH)
    noise = np.median(P, axis=0)
    excess = np.clip(P - noise, 0, None)
    left = (excess * (side & (dist < 0))).sum(axis=0)
    right = (excess * (side & (dist > 0))).sum(axis=0)
    strong = P > noise * 10 ** (STRONG_DB / 10)
    return pd.DataFrame(
        {
            "sideband_db": 10
            * np.log10(
                ((excess * side).sum(axis=0) + EPS) / ((P * body).sum(axis=0) + EPS)
            ),
            "sideband_frac": (strong & side).sum(axis=0) / side.sum(axis=0),
            "asymmetry_db": np.abs(10 * np.log10((left + EPS) / (right + EPS))),
            "snr_db": 10 * np.log10((P.max(axis=0) + EPS) / (noise + EPS)),
            "noise_floor_db": 10 * np.log10(noise + EPS),
            "speed": FREQS[k0] * WAVELENGTH / 2,
        }
    )


def load(path):
    """Return the feature table and center-cell signals for drones and birds."""
    data = np.load(path, allow_pickle=True)
    frames, centers = [], []
    for idx, row in enumerate(data):
        label = str(np.asarray(row[0]).squeeze())
        if label not in DRONES + BIRDS:
            continue
        X = np.asarray(row[1])
        center = X[512:768, :]
        f = features(power_spectrum(center))
        f["range_m"] = np.asarray(row[2]).ravel()
        f["split"] = np.asarray(row[4]).ravel().astype(int)
        f["label"], f["measurement"] = label, idx
        # Hash the whole segment (all five range cells), not only the center cell
        f["hash"] = [
            hashlib.md5(np.ascontiguousarray(X[:, j]).tobytes()).hexdigest()
            for j in range(X.shape[1])
        ]
        # An all-zero range cell means the segment ran off the radar's range edge
        cells = X.reshape(5, N, -1)
        f["edge"] = (np.abs(cells).max(axis=1) == 0).any(axis=0)
        frames.append(f)
        centers.append(center.T.astype(np.complex64))
    df = pd.concat(frames, ignore_index=True)
    df["abs_speed"] = df["speed"].abs()
    df["y"] = df["label"].isin(DRONES).astype(int)
    df["hard"] = (df["y"] == 0) | (df["abs_speed"] >= 0.5)
    return df, np.concatenate(centers)


def link_groups(df):
    """Merge recordings that share a duplicate segment into one CV group."""
    parent = {m: m for m in df["measurement"].unique()}

    def find(m):
        while parent[m] != m:
            m = parent[m]
        return m

    for _, ms in df[df["hash"].duplicated(keep=False)].groupby("hash")["measurement"]:
        roots = [find(m) for m in ms.unique()]
        for r in roots[1:]:
            parent[find(r)] = find(roots[0])
    return df["measurement"].map(find)


def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def xgb(**kw):
    return XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.1, random_state=0, **kw
    )


MODELS = {"logreg": logreg, "xgboost": xgb}


def grouped_scores(make, X, y, groups, train_ok=None):
    """Out-of-fold scores; training rows can be restricted with train_ok."""
    p = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(X, y, groups):
        if train_ok is not None:
            tr = tr[train_ok[tr]]
        p[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def boot_ci(y, p, groups, n_boot, seed=0):
    """95% interval from resampling whole recordings within each class."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(groups)
    cls = pd.Series(y).groupby(codes).first().to_numpy()
    # Sort once, then get each weighted AUC from cumulative weights (ties count half)
    order = np.argsort(p, kind="stable")
    ys, cs, ps = y[order], codes[order], p[order]
    starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
    aucs = []
    for _ in range(n_boot):
        w = np.zeros(len(uniq))
        for c in (0, 1):
            ids = np.flatnonzero(cls == c)
            w += np.bincount(rng.choice(ids, len(ids)), minlength=len(uniq))
        ws = w[cs]
        pos = np.add.reduceat(ws * ys, starts)
        neg = np.add.reduceat(ws * (1 - ys), starts)
        below = np.cumsum(neg) - neg
        aucs.append((pos * (below + neg / 2)).sum() / (pos.sum() * neg.sum()))
    return np.percentile(aucs, [2.5, 97.5])


def auc_row(y, p, groups, n_boot):
    lo, hi = boot_ci(y, p, groups, n_boot)
    return {"auc": roc_auc_score(y, p), "ci_low": lo, "ci_high": hi}


def check_baseline(df, groups, n_boot):
    y, hard = df["y"].to_numpy(), df["hard"].to_numpy()
    rows = []
    for m, make in MODELS.items():
        for s, cols in FEATURES.items():
            p = grouped_scores(make, df[cols].to_numpy(), y, groups)
            for name, k in [("all", slice(None)), ("moving", hard)]:
                rows.append(
                    {
                        "model": m,
                        "features": s,
                        "subset": name,
                        **auc_row(y[k], p[k], groups[k], n_boot),
                    }
                )
    return pd.DataFrame(rows)


def check_split(df, spectra, groups):
    """Score the released test segments two ways: released training set, and
    the same training set minus every recording in the fold being tested."""
    y = df["y"].to_numpy()
    train, test = (df["split"] == 1).to_numpy(), (df["split"] == 3).to_numpy()
    sets = {s: df[c].to_numpy() for s, c in FEATURES.items()}
    sets["full spectrum"] = spectra
    rows = []
    for m, make in MODELS.items():
        for s, X in sets.items():
            leaky = make().fit(X[train], y[train]).predict_proba(X[test])[:, 1]
            clean = grouped_scores(make, X, y, groups, train_ok=train)[test]
            a, b = roc_auc_score(y[test], leaky), roc_auc_score(y[test], clean)
            rows.append(
                {
                    "model": m,
                    "features": s,
                    "released_split": a,
                    "held_out_recordings": b,
                    "inflation": a - b,
                }
            )
    return pd.DataFrame(rows)


def check_drone_types(df, spectra, groups):
    """Same comparison for the six drone types (macro F1). Four folds, because
    D3, D4 and D5 have only four recordings each."""
    d = df["y"].to_numpy() == 1
    y = df["label"].map({k: i for i, k in enumerate(DRONES)}).to_numpy()
    train = d & (df["split"] == 1).to_numpy()
    test = d & (df["split"] == 3).to_numpy()
    idx = np.flatnonzero(d)
    leaky = xgb().fit(spectra[train], y[train].astype(int)).predict(spectra[test])
    clean = np.full(len(y), -1)
    for tr, te in StratifiedGroupKFold(4).split(idx, y[idx], groups[idx]):
        tr, te = idx[tr], idx[te]
        tr = tr[train[tr]]
        # Re-code labels in case a drone type is missing from this training fold
        classes, coded = np.unique(y[tr].astype(int), return_inverse=True)
        clean[te] = classes[xgb().fit(spectra[tr], coded).predict(spectra[te])]
    yt = y[test].astype(int)
    a = f1_score(yt, leaky, average="macro")
    b = f1_score(yt, clean[test], average="macro")
    return pd.DataFrame(
        [{"released_split": a, "held_out_recordings": b, "inflation": a - b}]
    )


def check_noise(df, centers, groups, n_boot, seed=0):
    """Is sideband_frac separating rotors, or signal quality?"""
    y, hard = df["y"].to_numpy(), df["hard"].to_numpy()
    rows = []

    def add(test, yy, pp, gg):
        rows.append(
            {
                "test": test,
                "n_drone": int(yy.sum()),
                "n_bird": int((yy == 0).sum()),
                **auc_row(yy, pp, gg, n_boot),
            }
        )

    for col in ["noise_floor_db", "snr_db"]:
        p = grouped_scores(xgb, df[[col]].to_numpy(), y, groups)
        add(f"{col} only (xgboost)", y[hard], p[hard], groups[hard])

    sf = df["sideband_frac"].to_numpy()
    add("sideband_frac", y[hard], sf[hard], groups[hard])
    band = pd.qcut(df.loc[hard, "snr_db"], 4)
    for b in band.cat.categories:
        k = band[band == b].index.to_numpy()
        if len(np.unique(y[k])) == 2:
            add(f"sideband_frac, SNR {b}", y[k], sf[k], groups[k])

    # Add white noise so every segment has the same SNR; drop those already worse
    rng = np.random.default_rng(seed)
    snr = df["snr_db"].to_numpy()
    for target in (30, 25, 20):
        k = np.flatnonzero(hard & (snr >= target))
        if len(np.unique(y[k])) < 2:
            continue
        x = centers[k].T
        P = power_spectrum(x)
        want = P.max(axis=0) / 10 ** (target / 10)
        # Noise power is exponential per bin, so its median is ln(2) x its mean
        mean = np.clip(want - np.median(P, axis=0), 0, None) / np.log(2)
        sd = np.sqrt(mean / (WINDOW**2).sum() / 2)
        noise = rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)
        f = features(power_spectrum(x + noise * sd))
        add(
            f"sideband_frac, all at about {target} dB SNR",
            y[k],
            f["sideband_frac"].to_numpy(),
            groups[k],
        )
    return pd.DataFrame(rows)


def check_lodo(df, groups, n_boot):
    """Hold out one drone type, and the birds in each test fold."""
    y, hard = df["y"].to_numpy(), df["hard"].to_numpy()
    X = df[FEATURES["spectral"]].to_numpy()
    bird, label = y == 0, df["label"].to_numpy()
    rows = []
    for m, make in MODELS.items():
        for d in DRONES:
            held = label == d
            sums, counts = np.zeros(len(y)), np.zeros(len(y))
            bi = np.flatnonzero(bird)
            for tr, te in GroupKFold(5).split(bi, groups=groups[bi]):
                train = np.r_[bi[tr], np.flatnonzero(~bird & ~held)]
                test = np.r_[bi[te], np.flatnonzero(held)]
                sums[test] += make().fit(X[train], y[train]).predict_proba(X[test])[
                    :, 1
                ]
                counts[test] += 1
            for name, extra in [("all", counts > 0), ("moving", (counts > 0) & hard)]:
                p = sums[extra] / counts[extra]
                rows.append(
                    {
                        "model": m,
                        "held_out": d,
                        "subset": name,
                        "n_drone_recordings": len(np.unique(groups[held])),
                        **auc_row(y[extra], p, groups[extra], n_boot),
                    }
                )
    return pd.DataFrame(rows)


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

    df, centers = load(args.data)
    df["group"] = link_groups(df)
    dup = df["hash"].duplicated()
    across = df.groupby("hash")["measurement"].nunique() > 1
    report(
        "duplicates",
        pd.DataFrame(
            [
                {
                    "segments": len(df),
                    "extra_copies": int(dup.sum()),
                    "duplicated_across_recordings": int(across.sum()),
                    "edge_segments": int(df["edge"].sum()),
                    "recordings": df["measurement"].nunique(),
                    "independent_groups": df["group"].nunique(),
                }
            ]
        ),
    )

    # Notebook setup (all segments, grouped by recording), then the cleaned setup
    report(
        "baseline_notebook",
        check_baseline(df, df["measurement"].to_numpy(), args.n_boot),
    )
    keep = (~dup & ~df["edge"]).to_numpy()
    clean, c_centers = df[keep].reset_index(drop=True), centers[keep]
    groups = clean["group"].to_numpy()
    report("baseline_clean", check_baseline(clean, groups, args.n_boot))

    # The released split keeps its duplicates, since they are part of the leak
    P = power_spectrum(centers.T)
    spectra = (10 * np.log10(P / P.max(axis=0) + EPS)).T.astype(np.float32)
    all_groups = df["group"].to_numpy()
    report("split", check_split(df, spectra, all_groups))
    report("drone_types", check_drone_types(df, spectra, all_groups))
    report("noise", check_noise(clean, c_centers, groups, args.n_boot))
    report("lodo", check_lodo(clean, groups, args.n_boot))
    print(f"\nSaved tables to {out}")


if __name__ == "__main__":
    main()
