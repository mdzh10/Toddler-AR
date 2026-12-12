# Toddler activity segmenter

A local app that divides a raw hip-worn accelerometer recording of a toddler into four activity
groups, every 0.5 s, using an ensemble of three models from the Toddler-AR study:

| Group | Meaning | Includes |
|---|---|---|
| **CARRIED** | Carried by an adult | carried by adult, picked up, set down |
| **SED** | Sedentary | sitting, lying down, held by adult (not moving), pushed on toy |
| **LPA** | Light activity | standing, kneeling, squatting, sit-to-stand, stand-to-sit |
| **MVPA** | Moderate-to-vigorous activity | walking, supported walking, crawling, climbing, running, jumping, rolling, riding a ride-on toy, sliding |

The groups are defined by observed posture and movement, not by measured energy expenditure.

You upload one or more recordings in your browser, and the app shows:

- **Timeline:** the whole signal, with each stretch colored by its activity group, and the model's
  certainty underneath. You can zoom into any part, and hovering shows each bout and the four
  group probabilities.
- **Totals:** minutes and share of time in each group, number of bouts and median bout length.
- **Minute by minute:** seconds in each group for every minute of the recording.
- **Bouts:** every run of the same group, with start, end, duration and certainty.
- **Data checks:** sampling rate, length, gaps, values beyond ±3 g, long periods without movement
  and device orientation, each with a plain-language explanation.
- **Downloads:** the predictions every 0.5 s, bouts and minute summaries as CSV files, and a
  self-contained HTML report. With several recordings, one table compares them all and everything
  can be downloaded as a ZIP file.

**Everything runs on your computer.** The app is served only to your own machine (`localhost`),
and recordings are never uploaded anywhere.

> **The trained model weights will be released later.** Until then the app starts, but cannot
> segment recordings. See [`../weights/README.md`](../weights/README.md).

## What the model was built for

The models were developed on 48 toddlers enrolled at 10–15 months of age, wearing an ActiGraph
wGT3X-BT on the hip (100 Hz, ±6 g), during video-annotated free play sessions of about 20 minutes.
In leave-one-child-out validation the ensemble reached a mean child macro-F1 of 0.778
(95% CI 0.744–0.798), with F1 of 0.77–0.79 for each group, and a mean absolute error of 0.75 min per
group in the time spent in each group (see [Choice of model](#choice-of-model)). The paper's best
single model, HARNet5 + MS-TCN++, reached 0.755 and can be chosen instead.

Keep in mind:

- **Recordings like the study's work best:** hip-worn ActiGraph, toddlers, supervised play.
- **Not in the training data:** sleep, naps, non-wear, car seats and strollers. A device that is
  not worn will usually be called SED; the data checks flag long periods without movement.
- **Not tested:** other ages, other wear sites, other devices, and sampling rates below 50 Hz.
  The app warns about these but still runs.
- Predictions are not smoothed. Very short bouts are kept as predicted, as in the paper.

## Install

You need Python 3.10–3.12 (3.11 recommended) and about 4 GB of disk space. A GPU is optional: on
a 2-core processor a 20-minute recording took about 1 minute with the Quick setting and 5 minutes
with Standard; most laptops are faster, and an NVIDIA GPU is much faster.

1. **Python.** If you don't have it, install [Miniconda](https://docs.conda.io/en/latest/miniconda.html),
   open the *Anaconda Prompt* (Windows) or a terminal (macOS, Linux) and run:

   ```bash
   conda create -n toddler-ar python=3.11 -y
   conda activate toddler-ar
   ```

2. **The code** (needs [git](https://git-scm.com/downloads)):

   ```bash
   git clone https://github.com/mdzh10/Toddler-AR
   cd Toddler-AR
   ```

3. **Packages:**

   ```bash
   pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu      # or .../whl/cu118 for an NVIDIA GPU
   pip install -r requirements.txt -r app/requirements.txt
   ```

4. **The trained weights** (once released): put the downloaded `.zip` file(s) in the `weights/`
   folder; the app unpacks them on its first start. You can also unzip all parts yourself,
   directly into `weights/` (not into a subfolder per zip file), so that `weights/manifest.json`
   and `weights/fold_01/` … `weights/fold_48/` exist; the zip files can then be deleted.
   See [`../weights/README.md`](../weights/README.md).

## Start the app

```bash
conda activate toddler-ar
cd Toddler-AR
python app/launch.py
```

The first start also prepares the installation, which takes a minute or two. Later starts skip
these steps:

- it unpacks the weight archives in `weights/` (all parts must be there), unless the weights are
  already unpacked;
- it downloads the HARNet5 architecture code ([OxWearables/ssl-wearables](https://github.com/OxWearables/ssl-wearables),
  at the commit the paper used) into `third_party/ssl-wearables`.

Your browser then opens at <http://localhost:8501>. To stop the app, close the browser tab and press
Ctrl+C in the terminal.

Without git, download ssl-wearables at commit `150550ea5d41800229c95e36f88f5bf0d2e7cf04` by hand
and put it in `third_party/ssl-wearables`, so that `third_party/ssl-wearables/sslearning` exists.

## Using it

1. **Add recordings** in the sidebar. Supported files:

   | File | What is read automatically |
   |---|---|
   | ActiGraph `.gt3x` | sampling rate, start time, device, idle-sleep periods |
   | ActiLife RAW `.csv` export | sampling rate, start time and device (from the 10-line header) |
   | Other `.csv` or `.txt` | X, Y, Z columns by name; sampling rate and start time from a time column, if there is one |
   | Excel `.xlsx` / `.xls` | as for `.csv`; Excel holds at most about 1 million rows (about 2.9 h at 100 Hz) |
   | NumPy `.npy` | an array of shape (N, 3) |

   The files must hold the **raw acceleration** (X, Y and Z, many samples per second), as the
   models were trained on it. Activity-count (epoch) files, such as ActiLife's 15-s or 60-s epoch
   exports, cannot be segmented; the app recognizes and refuses them.

2. **Check the settings** of each file. Anything the app could not read from the file is marked:
   choose the X, Y and Z columns, enter the sampling rate, or change the units (acceleration in g
   is expected; mg and m/s² are recognized and converted).
3. Press **Segment recordings**.

Under **Advanced** you can choose:

- **Speed:** *Standard* averages the models of all 48 study folds (each trained with one child
  left out); *Quick* averages 8 of them and is about 5 times faster. On three study recordings the
  two agreed at 98.9–99.7% of timestamps, and the minutes per group differed by at most 0.08 min.
- **Run on:** the processor or an NVIDIA GPU.
- **Model:** the recommended model, or a comparison model.

### What the downloaded files contain

| File | Contents |
|---|---|
| `*_predictions.csv` | one row every 0.5 s: `time_s` (seconds from the start), `timestamp` (clock time, when known), `prob_CARRIED`, `prob_SED`, `prob_LPA`, `prob_MVPA`, `group` (the most probable group) and `certainty` (the highest probability) |
| `*_bouts.csv` | one row per bout: group, start, end, duration and mean certainty |
| `*_per_minute.csv` | seconds in each group (and not classified) for every minute |
| `*_summary.json` | totals, data checks and settings |
| `*_report.html` | the timeline, totals, minute view and data checks in one file you can open in any browser |
| `summary_all_recordings.csv` | one row per recording, for comparing many recordings |

Each prediction stands for 0.5 s, so the minutes in a group are the number of predictions in that
group times 0.5 s, as in the paper. The first and last 2.5 s of each continuous stretch cannot be
classified (the model looks at 5-s windows) and are shown as *Not classified*, as are gaps in the
data.

## Many recordings at once (command line)

The same processing without the browser:

```bash
python app/segment_files.py --input path/to/recordings/ --output results/
python app/segment_files.py --input child01.gt3x child02.csv --output results/ --quick
python app/segment_files.py --input data.csv --sampling-rate 100 --columns ax ay az --output results/
```

Like the app, it unpacks the weights and downloads the HARNet5 code the first time it runs.

## How it works

Each continuous stretch of data is resampled to 50 Hz with the anti-aliasing filter used for the
training data. The three models then work as in the paper, with the paper's code and weights:

1. **HARNet5 + MS-TCN++** (`inference/predict.py`): the signal is clipped to ±3 g, a 5-s window is
   taken every 0.5 s, the fine-tuned HARNet5 network turns each window into a 512-number summary,
   and MS-TCN++ labels the sequence of summaries using about 22 s of context on each side.
2. **MS-TCN++ on raw acceleration** (script 149): MS-TCN++ reads the 50-Hz signal itself, using
   about 25 s of context on each side.
3. **MonoSelfPAB** (scripts 37, 55 and 63): a short-time Fourier transform turns every 0.5 s of
   signal into a token, and a transformer encoder pretrained on adult recordings (HUNT4) labels
   overlapping stretches of about 60 s.

The fold models of each method are averaged, the three methods' group probabilities are combined
by the geometric mean, and the most probable group is the prediction. No smoothing or other
post-processing is applied.

Checks: `app/tests/test_summary_engine.py` confirms that the app gives exactly the same
probabilities as `inference/predict.py`. On study recordings, the app's predictions with the
leave-one-child-out models agree with the paper's saved held-out predictions at 99.7–100% of
timestamps for HARNet5 + MS-TCN++ and MS-TCN++ on raw acceleration; the small differences come from
running in full precision on the processor instead of mixed precision on the GPU.

### Choice of model

The app uses an **ensemble of the paper's three temporal models**: HARNet5 + MS-TCN++ (the paper's
best model), MonoSelfPAB and MS-TCN++ on raw acceleration. Their group probabilities are combined
by the geometric mean. The ensemble was chosen on the paper's saved leave-one-child-out predictions,
which come only from models that never saw the child being predicted, and scored exactly as in the
paper (same 110,582 timestamps, every child weighted equally):

| | HARNet5 + MS-TCN++ (paper) | Ensemble | Difference (95% CI) |
|---|---|---|---|
| Macro-F1 | 0.755 | 0.778 | +0.023 (0.015 to 0.032); higher for 43 of 48 children |
| Accuracy | 0.790 | 0.810 | +0.020 (0.014 to 0.025) |
| Segment F1@50 | 0.487 | 0.534 | +0.047 (0.032 to 0.064) |
| Edit score | 66.9 | 69.9 | +3.1 (1.5 to 4.9) |
| Duration MAE, min per group | 0.733 | 0.748 | +0.015 (−0.032 to 0.063) |

F1 rose for every group (CARRIED 0.763 to 0.786, SED 0.751 to 0.779, LPA 0.758 to 0.777, MVPA
0.743 to 0.766); the error in the time spent in each group did not change meaningfully.

How it was chosen (all scripts and aggregate results are in [`model_selection/`](model_selection)):

1. `evaluate_ensembles.py` tested six ensembles fixed in advance (equal-weight arithmetic means)
   against a rule written before seeing the results. The three-model arithmetic mean had the highest
   macro-F1 (0.773) but its duration MAE was slightly higher (0.786), so the rule chose
   HARNet5 + MS-TCN++ with MonoSelfPAB (macro-F1 0.769, MAE 0.723).
2. `search_ensembles.py` then searched every subset of the eight configurations, combined by the
   arithmetic or the geometric mean, and weighted means. Because picking the best of hundreds of
   ensembles on the same children is optimistic, the whole search was repeated 48 times without one
   child and the pick scored on that child. This honest estimate of "search, then use the winner" was
   macro-F1 0.778 (+0.023), the same as the winner's own score, and 46 of the 48 searches picked the
   same ensemble (the three temporal models plus random forest, geometric mean). Weighted means did
   worse (0.773).
3. Random forest added 0.0005 macro-F1 but lowered segment F1@50 and raised the duration error, and
   it would need the 183-feature pipeline, so the app uses the three temporal models alone
   (`compare_chosen.py` gives the table above).

The ensemble is not part of the submitted paper. Its estimate is as honest as the paper's own
(nested selection, held-out children only), but it has not been tested on new children.

**Weights.** HARNet5 + MS-TCN++ and MS-TCN++ on raw acceleration use the 48 leave-one-child-out
models of the paper, averaged. The paper's MonoSelfPAB fold models were not kept, so the app's
MonoSelfPAB is one model fitted on all 48 children with the paper's recipe
(`train_monoselfpab_release.py`). Quick mode averages 8 of the 48 fold models; MonoSelfPAB always
runs once.

## For developers

```
app/
├── launch.py              prepares the installation, then starts the app (localhost only)
├── streamlit_app.py       the user interface
├── segment_files.py       command-line batch processing
├── model_config.json      the recommended model and comparison models
├── toddler_segmenter/
│   ├── readers.py         .gt3x, ActiLife .csv, other .csv/.txt, Excel and .npy readers
│   ├── quality.py         data checks
│   ├── engine.py          applies the trained models (uses inference/predict.py)
│   ├── setup_local.py     first-start checks: packages, weight archives, HARNet5 code
│   ├── summary.py         bouts, totals, minute summaries
│   ├── plots.py           interactive figures
│   ├── report.py          downloads and the HTML report
│   └── groups.py          group names, definitions and colors
├── model_selection/       the evaluation of ensembles that chose the model
└── tests/                 pytest app/tests
```

The group colors (CARRIED `#8e44c9`, SED `#22a0c8`, LPA `#f2a600`, MVPA `#e0453a`) follow the
paper's figures and can be told apart with each common type of color blindness; group names are
always shown next to them.

Run the tests with `pytest app/tests`. The engine test needs the weights; the `.gt3x` test needs
`pygt3x` and the environment variable `PYGT3X_SAMPLE` pointing to
`tests/resources/ISM_Enabled.gt3x` of the [pygt3x repository](https://github.com/actigraph/pygt3x).

## Troubleshooting

- **"The trained model weights were not found"**: the weights are not released yet, or the
  `.zip` files are not in `weights/`, or a part is missing (the terminal says which). Start the app
  with `python app/launch.py`, which unpacks them. Set `TODDLER_AR_WEIGHTS` to use another folder.
- **"HARNet5 architecture code was not found"**: `python app/launch.py` downloads it when git is
  installed; otherwise see [Start the app](#start-the-app). Set `TODDLER_AR_UPSTREAM` to use another folder.
- **`.gt3x` files are not accepted**: install `pygt3x` (`pip install pygt3x`; it supports
  Python 3.10–3.13), or export the recording from ActiLife as a RAW `.csv` file.
- **Large files**: the upload limit is 2 GB per file; for very long recordings, use the command line.
- **Another program uses port 8501**: `python app/launch.py --server.port 8502`.

## Licences

The app code is MIT-licensed, like the rest of the repository. The HARNet5 weights it uses are
derived from the OxWearables ssl-wearables checkpoint and are under the University of Oxford
Academic Use Licence (non-commercial). `pygt3x` is GPL-3.0 and is installed separately.
