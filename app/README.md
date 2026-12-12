# Toddler activity segmenter

A local app that divides a raw hip-worn accelerometer recording of a toddler into four activity
groups, every 0.5 s, using the models from the Toddler-AR study:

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

The model was developed on 48 toddlers enrolled at 10–15 months of age, wearing an ActiGraph
wGT3X-BT on the hip (100 Hz, ±6 g), during video-annotated free play sessions of about 20 minutes.
In leave-one-child-out validation it reached a mean child macro-F1 of 0.755 (95% CI 0.727–0.780),
with F1 of 0.74–0.76 for each group, and a mean absolute error of 0.73 min per group in the time
spent in each group.

Keep in mind:

- **Recordings like the study's work best:** hip-worn ActiGraph, toddlers, supervised play.
- **Not in the training data:** sleep, naps, non-wear, car seats and strollers. A device that is
  not worn will usually be called SED; the data checks flag long periods without movement.
- **Not tested:** other ages, other wear sites, other devices, and sampling rates below 50 Hz.
  The app warns about these but still runs.
- Predictions are not smoothed. Very short bouts are kept as predicted, as in the paper.

## Install

You need Python 3.10–3.12 (3.11 recommended) and about 3 GB of disk space. A GPU is optional;
on an ordinary laptop a 20-minute recording takes about a minute with the Quick setting.

1. **Python.** If you don't have it, install [Miniconda](https://docs.conda.io/en/latest/miniconda.html),
   open the *Anaconda Prompt* (Windows) or a terminal (macOS, Linux) and run:

   ```bash
   conda create -n toddler-ar python=3.11 -y
   conda activate toddler-ar
   ```

2. **The code and the HARNet5 architecture:**

   ```bash
   git clone https://github.com/mdzh10/Toddler-AR
   cd Toddler-AR
   git clone https://github.com/OxWearables/ssl-wearables third_party/ssl-wearables
   git -C third_party/ssl-wearables checkout 150550ea5d41800229c95e36f88f5bf0d2e7cf04
   ```

3. **Packages:**

   ```bash
   pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu      # or .../whl/cu118 for an NVIDIA GPU
   pip install -r requirements.txt -r app/requirements.txt
   ```

4. **The trained weights** (once released): download them and unzip into `weights/`, so that
   `weights/manifest.json` exists. See [`../weights/README.md`](../weights/README.md).

## Start the app

```bash
conda activate toddler-ar
cd Toddler-AR
python app/launch.py
```

Your browser opens at <http://localhost:8501>. To stop the app, close the browser tab and press
Ctrl+C in the terminal.

## Using it

1. **Add recordings** in the sidebar. Supported files:

   | File | What is read automatically |
   |---|---|
   | ActiGraph `.gt3x` | sampling rate, start time, device, idle-sleep periods |
   | ActiLife RAW `.csv` export | sampling rate, start time and device (from the 10-line header) |
   | Other `.csv` or `.txt` | X, Y, Z columns by name; sampling rate and start time from a time column, if there is one |
   | Excel `.xlsx` / `.xls` | as for `.csv`; Excel holds at most about 1 million rows (about 2.9 h at 100 Hz) |
   | NumPy `.npy` | an array of shape (N, 3) |

2. **Check the settings** of each file. Anything the app could not read from the file is marked:
   choose the X, Y and Z columns, enter the sampling rate, or change the units (acceleration in g
   is expected; mg and m/s² are recognized and converted).
3. Press **Segment recordings**.

Under **Advanced** you can choose:

- **Speed:** *Standard* averages all 48 models from the study (one model was trained with each
  child left out); *Quick* averages 8 of them and is about 6 times faster.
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

## How it works

The app uses the same preprocessing and model code as the paper (`inference/predict.py`), with
no changes:

1. Each continuous stretch of data is resampled to 50 Hz with the anti-aliasing filter used for
   the training data, and every axis is clipped to ±3 g.
2. A 5-s window is taken every 0.5 s. The fine-tuned HARNet5 network turns each window into a
   512-number summary, and MS-TCN++ labels the whole sequence of summaries, using about 22 s of
   context on each side.
3. The four group probabilities from the selected models are averaged; the most probable group
   is the prediction. No smoothing or other post-processing is applied.

`app/tests/test_summary_engine.py` checks that the app gives exactly the same probabilities as
`inference/predict.py`.

### Choice of model

*(Filled in after the ensemble evaluation; see `model_selection/`.)*

## For developers

```
app/
├── launch.py              starts the app (localhost only)
├── streamlit_app.py       the user interface
├── segment_files.py       command-line batch processing
├── model_config.json      the recommended model and comparison models
├── toddler_segmenter/
│   ├── readers.py         .gt3x, ActiLife .csv, other .csv/.txt, Excel and .npy readers
│   ├── quality.py         data checks
│   ├── engine.py          applies the trained models (uses inference/predict.py)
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

- **"The trained model weights were not found"**: the weights are not released yet, or
  `weights/manifest.json` is missing. Set `TODDLER_AR_WEIGHTS` to use another folder.
- **"HARNet5 architecture code was not found"**: clone ssl-wearables into
  `third_party/ssl-wearables` (step 2 of the installation). Set `TODDLER_AR_UPSTREAM` to use another folder.
- **`.gt3x` files are not accepted**: install `pygt3x` (`pip install pygt3x`; it supports
  Python 3.10–3.13), or export the recording from ActiLife as a RAW `.csv` file.
- **Large files**: the upload limit is 2 GB per file; for very long recordings, use the command line.
- **Another program uses port 8501**: `python app/launch.py --server.port 8502`.

## Licences

The app code is MIT-licensed, like the rest of the repository. The HARNet5 weights it uses are
derived from the OxWearables ssl-wearables checkpoint and are under the University of Oxford
Academic Use Licence (non-commercial). `pygt3x` is GPL-3.0 and is installed separately.
