# Toddler Activity Recognition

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
- **Comparison with reference labels** (optional): if you have observed activity labels for a
  recording, the predictions are compared with them using the paper's measures, with the
  reference and predicted groups side by side.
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

You need Python 3.10 or 3.11 (3.11 recommended) and about 4 GB of disk space. A GPU is optional: on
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

## Input files

### Recordings

| File | What is read automatically |
|---|---|
| ActiGraph `.gt3x` | sampling rate, start time, device, idle-sleep periods |
| ActiLife RAW `.csv` export | sampling rate, start time and device (from the 10-line header); a time or label column, if added |
| Other `.csv` or `.txt` | X, Y, Z columns by name; sampling rate and start time from a time column, if there is one; a label column, if there is one |
| Excel `.xlsx` / `.xls` | as for `.csv`; Excel holds at most about 1 million rows (about 2.9 h at 100 Hz) |
| NumPy `.npy` | an array of shape (N, 3): X, Y, Z |

A recording must hold:

- **Raw acceleration** of the three axes (X, Y, Z), many samples per second, from an
  accelerometer worn on the **hip**. Activity-count (epoch) files, such as ActiLife's 15-s or 60-s
  epoch exports with `Axis1`, `Axis2`, `Axis3` columns, cannot be segmented; the app recognizes
  and refuses them. Export RAW data from ActiLife, or upload the `.gt3x` file.
- **Units:** g, as ActiGraph records. Milli-g and m/s² are recognized from the size of gravity and
  converted; you can also set the units.
- **Sampling rate:** 100 Hz as in the study, or anything from 50 Hz up (the signal is resampled to
  50 Hz). 25–50 Hz runs with a warning; below 25 Hz is not supported. The rate is read from the
  `.gt3x` file, the ActiLife header or a time column; otherwise you type it in.
- **Length:** at least 10 s. Each continuous stretch needs at least 5 s, and its first and last
  2.5 s are not classified (the models look at 5-s windows).

In `.csv`, `.txt` and Excel tables:

- **Columns** may be separated by commas, semicolons or tabs, and a header row is optional. The X,
  Y and Z columns are found by their names (for example `X`, `ax`, `acc_x`, `Accelerometer X` or
  `Axis X`); otherwise you choose them. Other columns are ignored.
- **A time column** (optional; named, for example, `timestamp`, `time`, `datetime` or `seconds`)
  can hold clock times (`2024-11-04 09:00:00.010` or `09:00:00.010`), Unix time, or elapsed
  seconds or milliseconds. It gives the start time and the sampling rate, and missing rows are
  left out rather than filled in. Times rounded to whole seconds also work.
- **A label column** (optional) with the observed activity of each sample is compared with the
  predictions (see [Reference labels](#reference-labels-optional)).

A minimal file (the sampling rate is then typed in):

```
x,y,z
-0.512,-0.803,0.214
-0.509,-0.806,0.211
...
```

A file with times (which give the sampling rate and start time) and observed labels:

```
timestamp,x,y,z,activity
2024-11-04 09:00:00.000,-0.512,-0.803,0.214,sitting
2024-11-04 09:00:00.010,-0.509,-0.806,0.211,sitting
...
```

### Reference labels (optional)

Observed (ground-truth) activity labels can be given in two ways, in the settings of each
recording:

- **A label column in the recording file** (`.csv`, `.txt` or Excel): one label per sample, next
  to X, Y and Z. A column named, for example, `label`, `activity`, `behavior`, `annotation` or
  `y_orig`, or one whose values name activities, is found automatically; you can choose another
  column or none.
- **A separate file of labels** (`.csv`, `.txt`, `.xlsx`, `.xls`) in one of three layouts. A
  header row is optional; the app guesses the columns and layout, and you can correct them.

  *A time for each label.* Each label holds from its time until the next row. The rows can be
  evenly spaced (every sample, every 0.5 s, every second, …; a gap of more than 1.5 row spacings
  then counts as unlabelled) or one row per change of activity (the last label then holds for a
  typical row spacing; use start and end columns to mark the end exactly).

  ```
  time,label
  09:00:00.0,sitting
  09:00:00.5,sitting
  09:00:01.0,sit-to-stand
  ...
  ```

  *Start and end of each bout.* One row per labelled bout; time outside the bouts is not compared.

  ```
  start,end,label
  09:00:00.0,09:00:12.5,sitting
  09:00:12.5,09:00:14.0,sit-to-stand
  09:00:14.0,09:01:02.0,standing
  ...
  ```

  *One label per sample, without times.* Exactly as many rows as the recording has samples, in the
  same order (here the study's activity codes).

  ```
  y_orig
  16
  16
  ...
  ```

  **Times must use the same format as the recording:** clock times (with or without the date;
  they are lined up with the recording's start time, so the recording must state it), Unix time,
  or elapsed time in the units and from the origin of the recording's time column (seconds from
  the start when the recording has no time column). If both a label column and a separate file
  are given, the separate file is used.

The labels can be:

- the study's activities, by name in common spellings (`sitting`, `Sit-to-stand`, `walking`,
  `lying`, `supported walking`, …) or by their codes 0–23 in
  [`configs/labels.yaml`](../configs/labels.yaml);
- the group names (`CARRIED`, `SED`, `LPA`, `MVPA`, also `sedentary`, `light`, …) or the group
  codes 0–3 (in that order). For numbers, the app guesses which of the two codes is meant (activity
  codes when any number is above 3), and you can switch.

Activities are assigned to the groups as in the paper:

| Group | Activities (codes) |
|---|---|
| CARRIED | carried by adult (0), picked up (9), set down (14) |
| SED | held by adult (5), lie down (8), pushed on toy (10), sitting (16) |
| LPA | kneeling (7), sit down / stand-to-sit (15), squatting (19), stand up / sit-to-stand (20), standing (21) |
| MVPA | climb down (1), climb up (2), crawl (3), jumping (6), ride a ride-on toy (11), roll around (12), run (13), slide down a surface (17), slide down slide (18), supported walking (22), walk (23) |

Falling (4) was left out in the study and is not compared, nor are empty cells, `-1` and labels
such as `unknown` or `out of view`. Labels the app does not recognize are not compared until you
assign them a group in the table **Reference labels and their groups**, which shows how every
label was read.

## Using it

1. **Add recordings** in the sidebar (see [Input files](#input-files)).
2. **Check the settings** of each file. Anything the app could not read from the file is marked:
   choose the X, Y and Z columns, enter the sampling rate, or change the units.
3. **Reference labels (optional).** A label column found in the file is shown there, with how many
   of its labels were recognized; you can choose another column, none, or upload a separate file
   of labels.
4. Press **Segment recordings**.

Under **Advanced** you can choose:

- **Speed:** *Standard* averages the models of all 48 study folds (each trained with one child
  left out); *Quick* averages 8 of them and is about 5 times faster. On three study recordings the
  two agreed at 98.9–99.7% of timestamps, and the minutes per group differed by at most 0.08 min.
- **Run on:** the processor or an NVIDIA GPU.
- **Model:** the recommended model, or a comparison model.

### Comparing with reference labels

With reference labels, a **Comparison with reference labels** tab appears. Each 0.5-s prediction
is compared with the reference label at its centre, as in the paper, and only timestamps whose
label belongs to a group are compared (the tab says how many). It shows:

- **The paper's measures**, computed with the paper's code: agreement (accuracy), macro-F1 (over
  the groups present in the reference), segment F1@50 (with F1@10 and F1@25 below it) and edit
  score, which compare bouts, and the time error (mean absolute difference in minutes over the
  four groups), plus Cohen's κ.
- **A timeline** of the reference and predicted groups, with the disagreements marked. The main
  **Timeline** tab also shows the reference groups in a lane above the predicted ones, next to
  the signal (a switch hides them).
- **A confusion matrix:** how the reference time of each group was split over the predicted
  groups.
- **Minutes in each group** according to the reference and to the prediction, and per group the
  precision, recall, F1 and number of bouts.
- **Reference labels and their groups:** each label, how it was read, its group (which you can
  change) and its minutes.

The comparison is also added to the predictions (`reference_label`, `reference_group`), the
summary table, the report and the downloads. For recordings of the 48 children the models were
developed on, expect better agreement than for new children: the models were trained on them.

### What the downloaded files contain

| File | Contents |
|---|---|
| `*_predictions.csv` | one row every 0.5 s: `time_s` (seconds from the start), `timestamp` (clock time, when known), `prob_CARRIED`, `prob_SED`, `prob_LPA`, `prob_MVPA`, `group` (the most probable group) and `certainty` (the highest probability); with reference labels also `reference_label` and `reference_group` |
| `*_bouts.csv` | one row per bout: group, start, end, duration and mean certainty |
| `*_per_minute.csv` | seconds in each group (and not classified) for every minute |
| `*_summary.json` | totals, data checks and settings; with reference labels also all comparison measures and the confusion matrix |
| `*_report.html` | the timeline, totals, minute view, data checks and any comparison with reference labels in one file you can open in any browser |
| `summary_all_recordings.csv` | one row per recording, for comparing many recordings; with reference labels also the main comparison measures (`reference_*`) |
| `*_comparison_per_group.csv` | with reference labels: minutes per group (reference, predicted, difference), precision, recall, F1 and bouts |
| `*_reference_labels.csv` | with reference labels: each label, how it was read, its group and its minutes |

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
python app/segment_files.py --input child01.csv --reference child01_labels.csv --output results/
```

A label column in a recording is used automatically (`--label-column` names it, `--label-column
none` ignores it); `--reference` gives a separate label file for a single recording. Like the app,
it unpacks the weights and downloads the HARNet5 code the first time it runs.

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
│   ├── activities.py      the study's activities and codes, and their groups
│   ├── groundtruth.py     reference labels: reading, lining up, and the paper's measures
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
- **"This looks like an activity-counts (epoch) file"**: the file holds counts per epoch, not raw
  acceleration. Upload the `.gt3x` file or export RAW data from ActiLife.
- **"The reference labels … do not overlap the recording"**: the label times and the recording use
  different clocks or origins. Give the labels in the same time format as the recording (for
  example clock times when the recording states its start time, or seconds from its start).
- **"The reference labels give clock times, but the start time of the recording is unknown"**: the
  recording has no header or time column; give the label times as seconds from the start instead.
- **"… has no time column and N labels, but the recording has M samples"**: a label file without
  times needs exactly one label per sample; otherwise add a time column.
- **Labels "not recognized"**: assign them a group in **Reference labels and their groups** (or
  leave them out), or rename them to the study's activities.
- **Large files**: the upload limit is 2 GB per file; for very long recordings, use the command line.
- **Another program uses port 8501**: `python app/launch.py --server.port 8502`.

## Licences

The app code is MIT-licensed, like the rest of the repository. The HARNet5 weights it uses are
derived from the OxWearables ssl-wearables checkpoint and are under the University of Oxford
Academic Use Licence (non-commercial). `pygt3x` is GPL-3.0 and is installed separately.
