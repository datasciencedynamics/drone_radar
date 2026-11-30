<p align="left">
  <img src="[https://raw.githubusercontent.com/datasciencedynamics/datasciencedynamics.github.io/refs/heads/main/Astro/public/data_science_dynamics_logo.svg](https://raw.githubusercontent.com/datasciencedynamics/datasciencedynamics.github.io/refs/heads/main/Astro/public/data_science_dynamics_logo.svg)" alt="Data Science Dynamics" width="250"/>
</p>

<table border="0" cellspacing="0" cellpadding="0">
  <tr>
    <td valign="middle">
      <h1>Auditing Shortcut Learning in Radar Drone-versus-Bird Classification</h1>
      <p>Public radar datasets are increasingly used to benchmark drone vs. bird classifiers, but reported accuracies can reflect dataset artifacts rather than target physics. This project audits those artifacts on the open KTH/Saab 77 GHz FMCW radar dataset, showing how hovering and range act as shortcuts, and evaluates micro-Doppler features that hold up once the shortcuts are removed.</p>
    </td>
    <td valign="middle" width="300" align="center">
      <img src="assets/drone_radar_logo.svg" alt="drone_radar" width="300"/>
    </td>
  </tr>
</table>

## Key findings

All results use measurement-grouped cross-validation (`GroupKFold` by measurement), so no recording appears in both training and testing.

1. **The released split leaks.** The dataset's train/validation/test indicator assigns segments randomly *within* each measurement. All 130 measurements have segments in more than one set, so near-duplicate segments 100 ms apart appear in both training and testing.
2. **Hovering is a shortcut.** The DJI drones (D1 to D3) hover in almost every segment. Body speed alone separates drones from birds with ROC AUC about 0.81, dropping to about 0.66 when only moving drones are compared with birds.
3. **Range is a shortcut.** Drones were recorded closer to the radar than birds; range alone reaches AUC about 0.69 on moving targets.
4. **Spectral features hold up.** Models trained only on micro-Doppler spectral descriptors (no speed, range, or SNR) keep their performance on moving drones.

| Model | Features | AUC (all) | AUC (moving drones vs. birds) |
|---|---|---|---|
| Logistic regression | shortcut (speed, range) | 0.805 | 0.663 |
| Logistic regression | spectral | 0.949 | 0.970 |
| Logistic regression | all | 0.980 | 0.974 |
| XGBoost | shortcut (speed, range) | 0.827 | 0.717 |
| XGBoost | spectral | 0.976 | 0.971 |
| XGBoost | all | 0.986 | 0.982 |

Adding speed and range raises overall AUC but changes moving-drone performance by at most 0.01: the overall gain largely reflects the shortcut.

The strongest single feature, `sideband_frac` (share of rotor sideband Doppler bins at least 6 dB above the noise floor, excluding zero-Doppler clutter), stays between 0.89 and 0.96 AUC within every range quartile, and all six drone types show higher median values than the main bird species.

## Background (plain language)

- **Radar** sends out radio waves and measures the echoes.
- **FMCW** (frequency modulated continuous wave) radar sweeps its frequency continuously, measuring distance and motion together.
- **Doppler shift** is the change in echo frequency caused by motion toward or away from the radar. At 77 GHz, 1 kHz of Doppler is roughly 2 m/s.
- **Micro-Doppler** is the extra frequency content from moving parts. Spinning rotor blades create distinct lines on both sides of the body's Doppler line; a bird body produces one main line.
- **Clutter** is echo from stationary background, which sits at 0 Hz Doppler.

## Dataset

Radar measurements on drones, birds and humans with a 77 GHz FMCW sensor (SAAB SIRS 1600), collected at KTH Royal Institute of Technology (Stockholm).

- Zenodo v2.0 (`.npy` format): [10.5281/zenodo.5896641](https://doi.org/10.5281/zenodo.5896641), license CC BY 4.0
- 130 measurements, 75,868 segments; each segment is 5 range cells x 256 time samples (about 15 ms) of complex radar data
- Classes: six drones (D1 to D6), birds (seagull, black-headed gull, heron, pigeon, raven), walking and running humans, and a corner reflector
- This project uses drones (label 1) vs. birds (label 0); humans and the corner reflector are excluded

The data is **not** included in this repository. Download `data_SAAB_SIRS_77GHz_FMCW.npy` and `ReadMe.txt` into `data/raw/`, and verify:

```bash
md5sum data/raw/data_SAAB_SIRS_77GHz_FMCW.npy
# expected: 01d66ba7b1ccc04477a9e69b2813f251
```

## Repository structure

```
drone_radar/
├── core/                 # reusable data and feature functions
├── modeling/             # training and evaluation scripts
├── notebooks/
│   └── 01_explore.ipynb  # full exploratory analysis (Steps 1 to 11)
├── preprocessing/        # data_gen.py, preprocessing.py, feat_gen.py (in progress)
├── Makefile
├── requirements.txt
└── setup.py
```

`make create_folders` also creates `data/` (gitignored: `raw/`, `interim/`, `processed/`, `external/`) and `models/` (`results/`, `eval/`, `eval/lodo/`).

### Notebook guide (`notebooks/01_explore.ipynb`)

| Step | What it does |
|---|---|
| 1 | Load the data and count measurements and segments per label |
| 2 to 3 | Check how the released split assigns segments within measurements |
| 4 to 5 | Doppler spectrum and time-Doppler view for a drone and a bird |
| 6 to 7 | Body-speed shortcut and speed-only baseline |
| 8 to 9 | Micro-Doppler features; noise-aware sideband features |
| 10 | Robustness of `sideband_frac` by range band and target type |
| 11 | Shortcut vs. spectral vs. combined models (logistic regression, XGBoost) |

## Setup

```bash
conda activate conda_312          # existing Python 3.12 env
python -m venv radar_venv
source radar_venv/bin/activate
pip install -r requirements.txt
make create_folders
```

Run `make help` to list all targets. The scripted pipeline (`make preproc_pipeline`, `make train_models`, `make eval_models`, `make eval_lodo`) is in progress; the notebook currently holds the full analysis.

Notebooks are committed with outputs stripped (`nbstripout`).

## Roadmap

- [ ] Move notebook logic into `preprocessing/` and `core/` so `make preproc_pipeline` reproduces it
- [ ] Measurement-level bootstrap confidence intervals for key AUCs
- [ ] Leave-one-drone-out evaluation (generalization to unseen drone types)
- [ ] Calibration and abstention analysis
- [ ] Time-to-decision: accumulating evidence across consecutive segments
- [ ] Interactive decision-surface app

## Citation

If you use the dataset, cite:

> A. Karlsson, M. Jansson and M. Hämäläinen, "Model-Aided Drone Classification Using Convolutional Neural Networks," *2022 IEEE Radar Conference (RadarConf22)*, 2022, pp. 1-6, doi: 10.1109/RadarConf2248738.2022.9764194.

## Author

Leonid Shpaner, M.S. · [Data Science Dynamics](https://datasciencedynamics.com)
