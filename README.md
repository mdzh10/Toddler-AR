# Toddler-AR

Code and results for the paper **"Learning from adults to measure toddlers: Pretrained and
temporal deep learning for hip-worn accelerometry"** (Hasan, Honegger, Welch, Albert and Kwon;
submitted to *PLOS ONE*).

The study recognizes four observation-defined activity groups every 0.5 s from a single
hip-worn accelerometer in 48 toddlers enrolled at 10–15 months of age: being carried by an
adult (CARRIED), sedentary behavior (SED), light physical activity (LPA) and
moderate-to-vigorous physical activity (MVPA). Eight configurations are compared by
leave-one-subject-out (LOSO) cross-validation on identical timestamps: three feature-based
classifiers (random forest, LightGBM, XGBoost), HARNet5 trained from scratch, HARNet5
pretrained on UK Biobank wrist data, MS-TCN++ on raw acceleration, MonoSelfPAB, and
pretrained HARNet5 followed by MS-TCN++ (HARNet5 + MS-TCN++).

| Configuration | Macro-F1 (95% CI) | Segment F1@50 | Duration MAE, min |
|---|---|---|---|
| Random forest | 0.689 (0.660 to 0.716) | 0.281 | 1.145 |
| LightGBM | 0.697 (0.668 to 0.724) | 0.274 | 1.081 |
| XGBoost | 0.700 (0.671 to 0.726) | 0.279 | 1.046 |
| HARNet5, scratch | 0.687 (0.657 to 0.716) | 0.325 | 1.024 |
| HARNet5, pretrained | 0.740 (0.713 to 0.764) | 0.357 | 0.746 |
| MS-TCN++, raw acceleration | 0.713 (0.680 to 0.743) | 0.479 | 1.233 |
| MonoSelfPAB | 0.733 (0.701 to 0.761) | 0.461 | 0.804 |
| **HARNet5 + MS-TCN++** | **0.755 (0.727 to 0.780)** | **0.487** | **0.733** |

All results reported in the paper, with links to the tables they come from, are in
[`results/README.md`](results/README.md).

> **Trained model weights will be released later.** The weights of the models trained in this
> study (HARNet5, HARNet5 + MS-TCN++ and MS-TCN++ on raw acceleration for each of the 48
> leave-one-subject-out folds, and one MonoSelfPAB model) are not yet available in this
> repository. They will be published later as a GitHub release asset. The analysis code,
> configurations and result tables do not depend on them; only the Toddler Activity Recognition
> app in `app/` and the inference script in `inference/` need them.

## Contents

```
configs/          settings of each experiment (one YAML file per experiment)
src/toddler_ar/   shared library: resampling, labels, features, splits, models, metrics
scripts/          numbered analysis scripts, run in the order given below
results/          aggregate result tables and their summary (README.md)
paper_tools/      scripts that draw manuscript figures
tools/            helper tools (reference data, statistics from the supporting data,
                  results summary, export of trained weights)
inference/        applies the trained models to new recordings (needs the trained weights,
                  to be released later)
app/              local app that segments new recordings into the four groups, with a
                  color-coded timeline, downloadable results and an optional comparison
                  with observed labels (see app/README.md)
tests/            unit tests
third_party/      where upstream repositories are placed (not included)
weights/          where the trained weights will be placed once released (not included)
```

## Running the Toddler Activity Recognition app

Toddler Activity Recognition, in [`app/`](app/README.md), is a local app for researchers. It
reads raw accelerometer recordings (ActiGraph `.gt3x`, ActiLife RAW `.csv`, other `.csv`/`.txt`
files with X, Y and Z columns, Excel or `.npy`), labels every 0.5 s as CARRIED, SED, LPA or MVPA,
and shows a color-coded timeline, the time spent in each group and downloadable results. It
combines three of the study's temporal models (HARNet5 + MS-TCN++, MS-TCN++ on raw
acceleration and MonoSelfPAB). Everything runs on your computer; recordings are not uploaded.

**Demo video** ([`app/demo/toddler-activity-recognition-demo.mp4`](app/demo/toddler-activity-recognition-demo.mp4)):
a 7-minute walkthrough of the app with on-screen captions, using two real study
recordings (a CSV file with video-coded labels and an ActiGraph `.gt3x` file) added together.

[![Demo video of the Toddler Activity Recognition app (7 min 43 s)](app/demo/demo-poster.jpg)](app/demo/toddler-activity-recognition-demo.mp4)

It needs Python 3.10 or 3.11, git and the trained weights (to be released later; see
[`weights/README.md`](weights/README.md)).

```bash
conda create -n toddler-ar python=3.11 -y
conda activate toddler-ar
git clone https://github.com/mdzh10/Toddler-AR
cd Toddler-AR
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu   # or .../whl/cu118 for an NVIDIA GPU
pip install -r requirements.txt -r app/requirements.txt
# put the weight .zip file(s) in weights/ (or unzip all parts directly into weights/), then:
python app/launch.py
```

The first start unpacks the weights and downloads the HARNet5 architecture code; later starts
skip this. The app then opens in the browser at <http://localhost:8501>: add one or more
recordings in the sidebar, check the settings it read from each file and press **Segment
recordings**. Press Ctrl+C in the terminal to stop it.

**Input.** Each recording must hold the raw acceleration of the three axes from a hip-worn
accelerometer, in g (mg and m/s² are converted), sampled at 50 Hz or more (100 Hz as in the study),
for at least 10 s. Activity-count (epoch) files cannot be segmented. In `.csv`, `.txt` and Excel
files the X, Y and Z columns are found by name, and a time column (clock times, Unix time or
elapsed seconds) is optional; without one, the sampling rate is typed in.

**Comparison with observed labels (optional).** If the activity of each moment was observed, the
labels can be given as a label column in the recording or as a separate file (a time and a label
per row, labelled bouts with start and end, or one label per sample), with times in the same
format as the recording. They can be the study's 23 activities (names or codes 0–23) or the four
groups; activities are grouped as in the paper. The app then compares the predictions with them,
using the paper's measures (macro-F1, segment F1, edit score, minutes per group), a confusion
matrix and a side-by-side timeline.

To process many recordings without the browser:

```bash
python app/segment_files.py --input path/to/recordings/ --output results/
python app/segment_files.py --input child01.csv --reference child01_labels.csv --output results/
```

[`app/README.md`](app/README.md) describes the input files and labels in detail, the outputs,
how the models were chosen and how they performed, and troubleshooting.

## Pretrained models

Two configurations start from models pretrained by other groups on large unlabeled adult
accelerometry datasets. Their weights are published by their authors:

| Model | Pretraining data | Pretrained weights | Used by |
|---|---|---|---|
| HARNet5 ([OxWearables/ssl-wearables](https://github.com/OxWearables/ssl-wearables); Yuan et al., 2024) | More than 700,000 person-days of wrist accelerometry from over 100,000 UK Biobank participants, multi-task self-supervised learning | [`model_check_point/mtl_5_best.mdl`](https://github.com/OxWearables/ssl-wearables/blob/150550ea5d41800229c95e36f88f5bf0d2e7cf04/model_check_point/mtl_5_best.mdl) at commit `150550e` (SHA-256 `74ffaefbafb467b7253d121ef71fe734ee03bc802ba33c33a6aa1aef7f91de5e`); also available with `torch.hub.load("OxWearables/ssl-wearables", "harnet5", class_num=5, pretrained=True)` | HARNet5, pretrained; HARNet5 + MS-TCN++ (scripts 61, 62, 89) |
| MonoSelfPAB ([ntnu-ai-lab/SelfPAB](https://github.com/ntnu-ai-lab/SelfPAB); Logacjov and Bach, 2024) | Unlabeled accelerometer recordings from the HUNT4 study, self-supervised masked reconstruction | [`params/MonoSelfPAB_upstream/upstream_model.ckpt`](https://github.com/ntnu-ai-lab/SelfPAB/blob/main/params/MonoSelfPAB_upstream/upstream_model.ckpt) (Git LFS) | MonoSelfPAB (script 63) |

If you use these pretrained weights, cite their original publications:

* Yuan H, Chan S, Creagh AP, Tong C, Acquah A, Clifton DA, et al. Self-supervised learning for
  human activity recognition using 700,000 person-days of wearable data. *npj Digit Med.*
  2024;7:91.
* Logacjov A, Bach K. Self-supervised learning with randomized cross-sensor masked
  reconstruction for human activity recognition. *Eng Appl Artif Intell.* 2024;128:107478.

HARNet5 from scratch and MS-TCN++ on raw acceleration use no pretrained weights. These
pretrained weights are the starting point for training; the weights of the models trained in
this study will be released later (see [`weights/README.md`](weights/README.md)).

## Checking the published results without the study data

The child-level results are published with the article as S1–S6 Data, using pseudonymous child
codes. The paired tests, child-level summaries, evaluation coverage and several duration
statistics in the paper can be recomputed from them:

```bash
pip install numpy pandas scipy matplotlib pillow
python tools/supporting_data_statistics.py --supporting <folder with S1_Data.csv, S4_Data.zip and S6_Data.zip>
python tools/build_results_summary.py
```

The first command writes `results/supporting_data_statistics/`; the second rebuilds
`results/README.md` from all tables in `results/`.

The figures that summarize results can also be drawn without the study data, from the
supporting information and `results/`:

```bash
# Fig 5, Fig 6, Fig 8, S1 Fig B and S1 Fig C (needs S1_Data.csv, S2_Data.csv and S4_Data.zip)
python paper_tools/render_result_figures.py --supporting <supporting folder> --output figures --check
# Fig 1, Fig 4 and S1 Fig D (needs S1_Data.csv and S6_Data.zip; written to <supporting folder>/figures/)
python paper_tools/render_seven_configuration_figures.py --paper <supporting folder>
```

`--check` confirms that S2 Data reproduce the activity summary in
`results/80_subject_fine_activity_error_analysis/`.

## Reproducing the analyses from the study data

### 1. What you need

**Study data.** The accelerometry and video annotations are not public. They are available on
request through the Institutional Review Board of the Ann & Robert H. Lurie Children's Hospital
of Chicago. The analyses use:

| File | Contents | Used by |
|---|---|---|
| `toddler_har_data_v4.h5` | For each child, group `W1/<child ID>` with `X_raw` (triaxial acceleration in g at 100 Hz, ActiGraph wGT3X-BT at the hip) and `y_orig` (the annotated activity, one of 23 codes, for every sample) | all experiments |
| `Growth-Data.csv` | Participant table | script 03, which balances the five model-selection groups |
| Annotation exports (`Annotation/W1/*.xls*`, `Annotation/W1_combined.json`, `Annotation/Growth-Data.csv`) | Original video-annotation records, including the seven children excluded for synchronization problems | script 132 only |

**Supporting information of the article.** `S1_Data.csv`, `S4_Data.zip` and `S6_Data.zip`
(and `S2_Data.csv` for the figures).
Scripts 88, 96 and 140 check their results against the published values, and script 140
reuses the published bootstrap intervals of the primary summary (their endpoints were drawn
once; redrawing changes them in the third decimal).

**Upstream code.** HARNet5 (ssl-wearables), TAL for HAR and SelfPAB, at the versions listed in
[`third_party/README.md`](third_party/README.md). The SelfPAB checkpoint needs
[Git LFS](https://git-lfs.com).

**Hardware and operating system.** The deep models were trained on one NVIDIA GeForce RTX 4090
(24 GB) with CUDA 11.8 under Windows; the feature-based classifiers and the analyses run on the
CPU. Training all deep configurations takes many GPU hours, and the experiment outputs need tens
of gigabytes of disk space (Experiment 61 alone writes about 6 GB). The raw-acceleration MS-TCN++
scripts (149–152) and `run_68_harnet5_pretraining_ablation.py` use Windows file locking and run
on Windows only; the other scripts are written to be platform-independent, but the paper's
results were produced on Windows.

### 2. Set up the environment

```bash
git clone https://github.com/mdzh10/Toddler-AR
cd Toddler-AR
conda create -n toddler-ar python=3.11 -y
conda activate toddler-ar
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install -e .
pytest                       # unit tests; a few skip until the upstream code and data are in place
```

`requirements.txt` pins the package versions used for the paper.

### 3. Put the data and upstream code in place

Run all commands from the repository root. Each experiment writes its outputs to a numbered
folder there (for example `61_harnet5_four_class_loso/`), which `.gitignore` keeps out of git.

```
Toddler-AR/
├── toddler_har_data_v4.h5
├── Growth-Data.csv
├── third_party/ssl-wearables/                                  (HARNet5)
├── 11_tal_repository_adapter_audit/third_party/tal_for_har/    (TAL for HAR)
├── 36_monoselfpab_compatibility_audit/upstream/SelfPAB/        (SelfPAB, with Git LFS)
└── reference/data/                                             (made by the next command)
```

```bash
# clone the upstream repositories as described in third_party/README.md, then:
python tools/prepare_reference_data.py --supporting <folder with S1_Data.csv, S4_Data.zip, S6_Data.zip> --output reference
```

Set these environment variables in every terminal you use (Linux and macOS shown; on Windows,
use `set NAME=value`):

```bash
export TODDLER_AR_REFERENCE=$PWD/reference                  # published values (scripts 88, 96, 140)
export TODDLER_AR_RAW_DATA=/path/to/folder/with/Annotation  # annotation exports (script 132 only)
export EXP60_PROJECT=$PWD                                   # feature-based classifiers (scripts 60, 60b, 60c)
export EXP60_INPUTS=60_classical_four_class_loso/inputs
export EXP60_OUT=60_classical_four_class_loso/out
export EXP60_RESULTS=60_classical_four_class_loso/results
export EXP60_FOLDS=03_subject_splits/outer_folds.csv
```

### 4. Run the experiments

Run the steps in this order; each step reads the outputs of the steps before it. Steps marked
GPU train deep models.

**A. Data preparation**

```bash
python scripts/00_audit_data.py                      # checks the study file           -> 01_data_audit/
python scripts/01_build_timeline_50hz.py             # 100 -> 50 Hz timeline           -> 02_timeline_50hz/
python scripts/02_describe_bouts.py                  # bout statistics                 -> 02b_bout_statistics/
python scripts/03_create_subject_splits.py           # five model-selection groups     -> 03_subject_splits/
python scripts/05_build_lightgbm_feature_cache.py    # 183 features every 0.5 s        -> 05_lightgbm_nested_context/
python scripts/11_prepare_tal_adapter.py --subject <any child ID>   # block definitions -> 11_tal_repository_adapter_audit/
python scripts/11_build_tal_full_cache.py            # contiguous annotated blocks     -> 11_tal_repository_adapter_audit/full_cache/
python scripts/57_prepare_four_group_data.py --timeline-only        # four-group labels -> 57_four_group_onefold/
python scripts/58_four_class_descriptives.py         # Table 1 (annotated activity)    -> 58_four_class_descriptives/
```

`--subject` names one child whose recording is used for the block-adapter audit outputs; any
child ID works.

**B. The eight configurations (leave-one-subject-out)**

```bash
# Random forest, LightGBM and XGBoost (CPU)
python scripts/60a_export_four_class_loso_inputs.py
python scripts/60_classical_four_class_loso.py
python scripts/60b_analyze_classical_four_class_loso.py
python scripts/60c_validate_classical_four_class_loso.py          # independent check

# HARNet5, pretrained (GPU); also writes the embeddings used by step 62
python scripts/61_harnet5_four_class_loso.py
python scripts/61b_analyze_harnet5_four_class_loso.py
python scripts/61c_validate_harnet5_four_class_loso.py

# HARNet5 + MS-TCN++ (GPU)
python scripts/62b_validate_four_class_loso.py --inputs-only       # checks the step-61 embeddings
python scripts/62_harnet5_mstcnpp_four_class_loso.py
python scripts/62b_validate_four_class_loso.py --experiment 62

# MonoSelfPAB (GPU)
python scripts/63_monoselfpab_four_class_loso.py
python scripts/62b_validate_four_class_loso.py --experiment 63

# comparison of the feature-based classifiers, HARNet5, HARNet5 + MS-TCN++ and MonoSelfPAB
python scripts/64_compare_four_class_loso.py

# HARNet5 from scratch (GPU) and the pretraining comparison
python scripts/68_harnet5_scratch_four_class_loso.py
python scripts/68b_validate_harnet5_scratch_loso.py
python scripts/69_compare_harnet5_pretraining_loso.py

# MS-TCN++ on raw acceleration (GPU, Windows); 152 runs 149 for each development group, then 151
python scripts/150_check_raw_mstcnpp_loso.py
python scripts/152_run_raw_mstcnpp_loso.py
```

For each held-out child, the deep models choose the number of training epochs from five shared
selection fits on the fixed participant groups of step 03 (validation children come from a
different group than the held-out child), then refit on all 47 other children and predict the
held-out child once. The `--children` option of scripts 61, 62, 63 and 149 runs a subset of
children, and `--aggregate-only` rebuilds the summary after all children have finished.

**C. Analyses**

```bash
python scripts/74_analyze_four_class_loso_errors.py         # class metrics, confusions, errors by context
python scripts/75_carried_binary_agreement.py               # CARRIED as a binary task (kappa, accuracy)
python scripts/80_analyze_subject_fine_activity_errors.py   # 23 activities, children, signal examples
python scripts/88_revision_saved_prediction_analysis.py     # duration agreement, coverage
python scripts/140_retained_temporal_evaluation.py          # segmentation, bout recovery, timing, exposure
python scripts/103_window_selection_audit.py                # window selection of the feature-based classifiers
python scripts/96_audit_endpoints_and_recordings.py         # recording-quality checks
python scripts/132_audit_synchronization_exclusions.py      # included versus excluded children
python scripts/151b_raw_mstcnpp_report_details.py           # raw-acceleration MS-TCN++: durations, confusions, epochs

# 30 Hz sensitivity analysis (GPU): refits the three HARNet5 configurations at 30 Hz
python scripts/89_run_rate_sensitivity_queue.py
python scripts/96_analyze_rate_sensitivity.py
```

Script 74 must run after step B; scripts 75, 80, 88, 140 and 96 read its aligned predictions.
Script 151b reads the outputs of step 152.

**D. Results summary and figures**

```bash
python tools/supporting_data_statistics.py --supporting <folder with S1_Data.csv, S4_Data.zip, S6_Data.zip>
python tools/build_results_summary.py
```

The scripts in `paper_tools/` draw the manuscript figures:

| Script | Figures | Inputs |
|---|---|---|
| `render_methods_figures.py --out <folder>` | Fig 1, Fig 3 | none (schematics) |
| `render_seven_configuration_figures.py --paper <folder>` | Fig 1, Fig 4, S1 Fig D (saved as `AppendixFigB`) | S1 and S6 Data in `<folder>` |
| `render_extended_segmentation.py --paper <folder>` | Fig 4 | S6 Data in `<folder>` |
| `render_result_figures.py --supporting <folder> --output <folder>` | Fig 5, Fig 6, Fig 8, S1 Fig B, S1 Fig C | S1, S2 and S4 Data; `results/74_four_class_loso_error_analysis/` |
| `render_placement_signals.py --project . --paper <folder>` | Fig 2 | four-group timeline of script 57; the placement drawing `<folder>/assets/figure2_placement.png` (not included) |
| `render_full_context_signals.py --project . --paper <folder>` | Fig 7, S1 Fig E (saved as `AppendixFigD`) | outputs of scripts 61, 62, 74 and 80; study data |

The other tools write to `<folder>/figures/`. Script 103 draws S1 Fig A
(`103_reviewer_reporting/AppendixFigE`), and script 88 also draws S1 Fig C from the study outputs
(`88_revision_validation/duration_agreement`).
Children are labeled with the pseudonyms of the supporting data (P01–P48).

### 5. Where each result in the paper comes from

| Paper | Produced by | Output |
|---|---|---|
| Table 1, annotated activity | 58 | `58_four_class_descriptives/four_class_summary.csv` |
| Table 2, performance of the eight configurations | 140; 151 for MS-TCN++ on raw acceleration | `140_retained_temporal_evaluation/analysis/model_summary.csv`, `149_raw_mstcnpp_four_class_loso/analysis/model_summary.csv` |
| Table 3, duration agreement | 88, 140 | `88_revision_validation/duration_class_summary.csv`, `140_retained_temporal_evaluation/analysis/duration_exposure_summary.csv` |
| Fig 1 (workflow) and Fig 3 (model architectures) | `paper_tools/render_methods_figures.py` | |
| Fig 2, sensor placement and signals | `paper_tools/render_placement_signals.py` | |
| Fig 4, segmentation | 140; `paper_tools/render_extended_segmentation.py` | `140_retained_temporal_evaluation/analysis/` |
| Fig 5, confusions and errors by context | 74; `paper_tools/render_result_figures.py` | `74_four_class_loso_error_analysis/confusion_long.csv`, `context_contrasts.csv` |
| Errors near group boundaries, in mixed windows and shared by all configurations (Results text) | 74 | `74_four_class_loso_error_analysis/summary.json` |
| CARRIED as a binary task (kappa and accuracy, Results text) | 75 | `74_four_class_loso_error_analysis/carried_binary_agreement.csv` |
| Fig 6, the 23 activities | 80; `paper_tools/render_result_figures.py` | `80_subject_fine_activity_error_analysis/activity_summary.csv` (S2 Data) |
| Fig 7, signal examples | 80; `paper_tools/render_full_context_signals.py` | `80_subject_fine_activity_error_analysis/examples.csv` |
| Fig 8, child-level performance | 140, 80; `paper_tools/render_result_figures.py` | child-level tables (S1 and S2 Data) |
| S1 Appendix: settings and selection | `configs/`; 60, 61, 62, 63, 68, 149 | `configs/*.yaml` |
| S1 Appendix: window selection (Table B, Fig A) | 103 | `103_reviewer_reporting/` |
| S1 Appendix: class metrics | 74 | `74_four_class_loso_error_analysis/class_metrics.csv` |
| S1 Appendix: paired comparisons | `tools/supporting_data_statistics.py` (from S1 Data) | `supporting_data_statistics/pairwise_tests.csv` |
| S1 Appendix: segmentation, timing, bout recovery, exposure | 140 | `140_retained_temporal_evaluation/analysis/` |
| S1 Appendix: durations of every configuration and Bland–Altman plots (Table I, Fig C) | 88; `paper_tools/render_result_figures.py` | `88_revision_validation/duration_class_summary.csv` (S4 Data) |
| S1 Appendix: activities and children (Table C, Figs B and D) | 80; `paper_tools/render_result_figures.py`, `paper_tools/render_seven_configuration_figures.py` | `80_subject_fine_activity_error_analysis/activity_summary.csv`; S1 and S2 Data |
| S1 Appendix: spectral example (Fig E) | 80; `paper_tools/render_full_context_signals.py` | `80_subject_fine_activity_error_analysis/examples.csv` |
| S1 Appendix: 30 and 50 Hz | 89, 96 | `96_revision_closure/rate_sensitivity/` |
| S1 Appendix: excluded children | 132 | `132_exclusion_audit/` |
| S1 Appendix: MS-TCN++ on raw acceleration (Tables M and N, text) | 151, 151b | `149_raw_mstcnpp_four_class_loso/analysis/` |

Outputs are written to the experiment folders; `results/` holds the aggregate tables under the
same names.

## Applying the trained models to a new recording

For a point-and-click interface, see the Toddler Activity Recognition app in [`app/`](app/README.md); the
command below is the bare inference script it builds on.

The trained weights are not yet available; they will be released later as a GitHub release
asset. This section describes how to use them once they are released. Until then, the steps
above reproduce the models from the study data.

```bash
git clone https://github.com/OxWearables/ssl-wearables third_party/ssl-wearables
git -C third_party/ssl-wearables checkout 150550ea5d41800229c95e36f88f5bf0d2e7cf04
# after the release: unzip all parts of the weights directly into weights/ (see weights/README.md), then:
python inference/predict.py --input my_recording.csv --sampling-rate 100 --output predictions/my_recording
```

`--input` accepts an ActiLife RAW `.csv` export (the 10-line file header is detected and
skipped), any `.csv` with X, Y, Z columns in g (`--columns` names them) or an `.npy` array of
shape (N, 3). The script writes `<output>_predictions.csv`, with the probability of each group
and the predicted group every 0.5 s (`--start-time 2024-11-04T09:00:00` adds clock times), and
`<output>_summary.json`, with the minutes and percentage of time in each group. `--model harnet5`
uses the standalone HARNet5 window classifier, `--folds 1-5` averages a subset of the 48 fold
models (default: all), and `--device cpu|cuda` selects the device.

Preprocessing matches the paper: resampling to 50 Hz with the same anti-aliasing filter,
clipping to ±3 g, 5-s windows every 0.5 s and no smoothing or other post-processing. Use the
same device and hip placement. The script does not detect non-wear. The models were developed
on video-referenced free-play sessions of about 20 minutes in indoor playrooms and have not yet
been validated on multi-day free-living recordings.

## Tests

```bash
pytest
```

Tests of the HARNet wrappers are skipped unless `third_party/ssl-wearables` is present; two
checks of study outputs are skipped without the restricted data.

## Licence

The code in this repository is released under the MIT Licence (see `LICENSE`). Upstream
repositories keep their own licences. The trained HARNet5 weights, to be released later, are derived
from the OxWearables ssl-wearables checkpoint and will be distributed under the University of
Oxford Academic Use Licence (non-commercial academic research).

## Funding

This work was supported by the National Institutes of Health (R01HL155113).
