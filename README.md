# Toddler-AR

Code for the paper **"Learning from adults to measure toddlers: Pretrained and
temporal deep learning for hip-worn accelerometry"** (Hasan, Honegger, Welch,
Albert and Kwon; submitted to *PLOS ONE*).

The study recognizes four observation-defined activity groups (carried movement
(CARRIED), sedentary behavior (SED), light physical activity (LPA) and
moderate-to-vigorous physical activity (MVPA)) every 0.5 s from a single
hip-worn accelerometer in 48 toddlers enrolled at 10–15 months of age, using leave-one-subject-out
(LOSO) cross-validation.

This repository contains

* the analysis and model-training code for the paper (`scripts/`, `src/`, `configs/`);
* an inference script that applies the trained HARNet5 + MS-TCN++ or HARNet5
  models to new recordings (`inference/predict.py`);
* the aggregate result tables behind the paper (`results/`) and the figure scripts (`paper_tools/`);
* unit tests (`tests/`).

The trained weights are distributed separately from the code, as a GitHub release asset (see [`weights/README.md`](weights/README.md)).
A summary of all results, with links to the underlying tables, is in [`results/RESULTS.md`](results/RESULTS.md).

## Pretrained models

Two of the configurations start from models pretrained by other groups on large
unlabeled adult accelerometry datasets. Their weights are published by their authors:

| Model | Pretraining data | Pretrained weights | Used by |
|---|---|---|---|
| HARNet5 ([OxWearables/ssl-wearables](https://github.com/OxWearables/ssl-wearables); Yuan et al., 2024) | More than 700,000 person-days of wrist accelerometry from over 100,000 UK Biobank participants, multi-task self-supervised learning | [`model_check_point/mtl_5_best.mdl`](https://github.com/OxWearables/ssl-wearables/blob/150550ea5d41800229c95e36f88f5bf0d2e7cf04/model_check_point/mtl_5_best.mdl) at commit `150550e` (SHA-256 `74ffaefbafb467b7253d121ef71fe734ee03bc802ba33c33a6aa1aef7f91de5e`); also available with `torch.hub.load("OxWearables/ssl-wearables", "harnet5", class_num=5, pretrained=True)` | HARNet5, pretrained; HARNet5 + MS-TCN++ (scripts 61, 62, 89) |
| MonoSelfPAB ([ntnu-ai-lab/SelfPAB](https://github.com/ntnu-ai-lab/SelfPAB); Logacjov and Bach, 2024) | Unlabeled accelerometer recordings from the HUNT4 study, self-supervised masked reconstruction | [`params/MonoSelfPAB_upstream/upstream_model.ckpt`](https://github.com/ntnu-ai-lab/SelfPAB/blob/main/params/MonoSelfPAB_upstream/upstream_model.ckpt) | MonoSelfPAB (script 63) |

HARNet5 from scratch and MS-TCN++ on raw acceleration use no pretrained weights.
Where to place each checkout is described in [`third_party/README.md`](third_party/README.md).

## Applying the trained models to a new recording

The models were trained on 100 Hz recordings from an ActiGraph wGT3X-BT worn at
the hip with a waist belt. Input is triaxial acceleration in g, in the device's
X, Y, Z axis order; use the same device placement for meaningful results.

```bash
git clone https://github.com/mdzh10/Toddler-AR
cd Toddler-AR
pip install -r requirements.txt

# architecture code for HARNet5 (see third_party/README.md)
git clone https://github.com/OxWearables/ssl-wearables third_party/ssl-wearables
git -C third_party/ssl-wearables checkout 150550ea5d41800229c95e36f88f5bf0d2e7cf04

# download and unzip the weights into weights/ (see weights/README.md), then:
python inference/predict.py --input my_recording.csv --sampling-rate 100 --output predictions/my_recording
```

`--input` accepts an ActiLife RAW `.csv` export (the 10-line file header is
detected and skipped), any `.csv` with X, Y, Z columns (`--columns` names them)
or an `.npy` array of shape (N, 3). The script writes

* `<output>_predictions.csv`: one row every 0.5 s with the probability of each
  group and the predicted group (`--start-time 2024-11-04T09:00:00` adds clock times);
* `<output>_summary.json`: minutes and percentage of time in each group.

Options: `--model harnet5` uses the standalone HARNet5 window classifier instead
of HARNet5 + MS-TCN++; `--folds 1-5` averages a subset of the 48 fold models
(default: all); `--device cpu|cuda`.

Preprocessing matches the paper: resampling to 50 Hz with the same
anti-aliasing filter, clipping to ±3 g, 5-s windows centred every 0.5 s, and no
smoothing or other post-processing. On a GPU the script uses the same mixed
precision as the paper; on a CPU it runs in full precision, which can change
probabilities in the last decimal places. The script does not detect non-wear;
remove non-wear periods before or after prediction. The models were developed
on video-referenced free-play sessions of about 20 minutes in indoor playrooms
and have not yet been validated on multi-day free-living recordings.

## Reproducing the analyses

The accelerometry and video annotations are not public. They are available on
request through the Institutional Review Board of the Ann & Robert H. Lurie
Children's Hospital of Chicago. The scripts expect the restricted files
`toddler_har_data_v4.h5` (acceleration and annotations) and `Growth-Data.csv`
(participant table, used only to balance the five model-selection groups) in
the repository root, and write each experiment's outputs to a numbered folder
there (for example `61_harnet5_four_class_loso/`). Upstream code needed by some
steps is listed in [`third_party/README.md`](third_party/README.md).

Run all commands from the repository root after `pip install -r requirements.txt`
and `pip install -e .`. The deep models need an NVIDIA GPU.

### 1. Data preparation

| Step | Script | Output |
|---|---|---|
| Audit the source file | `00_audit_data.py` | `01_data_audit/` |
| 100 → 50 Hz timeline | `01_build_timeline_50hz.py` | `02_timeline_50hz/` |
| Bout statistics | `02_describe_bouts.py` | `02b_bout_statistics/` |
| Five fixed model-selection groups | `03_create_subject_splits.py` | `03_subject_splits/` |
| 183 handcrafted features on the 0.5-s grid | `05_build_lightgbm_feature_cache.py` | `05_lightgbm_nested_context/` |
| Contiguous annotated blocks | `11_prepare_tal_adapter.py --subject <ID>`, then `11_build_tal_full_cache.py` | `11_tal_repository_adapter_audit/` |
| Four-group label timeline | `57_prepare_four_group_data.py --timeline-only` | `57_four_group_onefold/` |
| Descriptive statistics of the four groups | `58_four_class_descriptives.py` | `58_four_class_descriptives/` |

### 2. Models (leave-one-subject-out)

| Configuration in the paper | Scripts (run in order) | Output |
|---|---|---|
| Random forest, LightGBM, XGBoost (183 features; window length selected from 1, 3, 5, 10, 15 s) | `60a_export_four_class_loso_inputs.py` → `60_classical_four_class_loso.py` → `60b_analyze_classical_four_class_loso.py`; `60c_…` checks the results | `60_classical_four_class_loso/` |
| HARNet5, pretrained and fine-tuned | `61_harnet5_four_class_loso.py` → `61b_…`; `61c_…` checks | `61_harnet5_four_class_loso/` |
| HARNet5 + MS-TCN++ (uses the HARNet5 embeddings of step 61) | `62_harnet5_mstcnpp_four_class_loso.py`; `62b_validate_four_class_loso.py --experiment 62` checks | `62_harnet5_mstcnpp_four_class_loso/` |
| MonoSelfPAB | `63_monoselfpab_four_class_loso.py`; `62b_validate_four_class_loso.py --experiment 63` checks | `63_monoselfpab_four_class_loso/` |
| HARNet5 trained from scratch | `68_harnet5_scratch_four_class_loso.py`; `68b_…` checks | `68_harnet5_scratch_four_class_loso/` |
| MS-TCN++ on raw acceleration | `150_check_raw_mstcnpp_loso.py` (pre-launch checks) → `152_run_raw_mstcnpp_loso.py` (runs `149_raw_mstcnpp_four_class_loso.py` for each development group, then `151_analyze_raw_mstcnpp_loso.py`) | `149_raw_mstcnpp_four_class_loso/` |

Scripts 60, 60b and 60c read their folders from environment variables:

```bash
export EXP60_PROJECT=$PWD
export EXP60_INPUTS=60_classical_four_class_loso/inputs
export EXP60_OUT=60_classical_four_class_loso/out
export EXP60_RESULTS=60_classical_four_class_loso/results
export EXP60_FOLDS=03_subject_splits/outer_folds.csv
```

`run_68_harnet5_pretraining_ablation.py` is a Windows-only wrapper that runs 68,
68b and 69 in sequence; on other systems run those scripts directly. The raw-acceleration
MS-TCN++ scripts (149–152) use Windows file locking (`msvcrt`) to keep parallel
workers apart and, as written, run on Windows only.

### 3. Comparisons

| Analysis | Script | Output |
|---|---|---|
| Comparison of the feature-based and pretrained models (Friedman test, pairwise Wilcoxon signed-rank tests with Holm correction, participant bootstrap) | `64_compare_four_class_loso.py` | `64_four_class_loso_comparison/` |
| Pretrained versus scratch HARNet5 | `69_compare_harnet5_pretraining_loso.py` | `69_harnet5_pretraining_loso_comparison/` |
| Raw-acceleration MS-TCN++ versus the pretrained models | `151_analyze_raw_mstcnpp_loso.py` | `149_raw_mstcnpp_four_class_loso/analysis/` |

### 4. Further analyses reported in the paper

| Analysis | Script | Output |
|---|---|---|
| Class-specific recognition, confusions, errors near group boundaries, in mixed-activity windows and in short bouts, signal descriptors of errors | `74_analyze_four_class_loso_errors.py` | `74_four_class_loso_error_analysis/` |
| Recognition of the 23 annotated activities and of each child; paired signal examples | `80_analyze_subject_fine_activity_errors.py` | `80_subject_fine_activity_error_analysis/` |
| Duration agreement (bias, limits of agreement), evaluation coverage, native HARNet5 timeline | `88_revision_saved_prediction_analysis.py` | `88_revision_validation/` |
| Segment F1, bout recovery by duration, onset and offset errors, exposure-normalized and gross duration errors | `140_retained_temporal_evaluation.py` | `140_retained_temporal_evaluation/` |
| 30 Hz sensitivity analysis | `89_run_rate_sensitivity_queue.py` (refits the three HARNet5 configurations at 30 Hz with `89_harnet_rate_loso.py` and script 62), then `96_analyze_rate_sensitivity.py` | `89_harnet_rate_loso/`, `96_revision_closure/rate_sensitivity/` |
| Development-based window selection of the feature-based classifiers | `103_window_selection_audit.py` | `103_reviewer_reporting/` |
| Recording-quality checks and evaluation endpoints | `96_audit_endpoints_and_recordings.py` | `96_revision_closure/` |
| Characteristics of the children excluded for synchronization problems | `132_audit_synchronization_exclusions.py` | `132_exclusion_audit/` |

Run 74 before 80, 88, 96 and 140, which read its aligned predictions. Scripts 88,
96 and 140 also check their results against the published supporting data and
expect the manuscript folder, with S1–S6 Data in its `data/` subfolder, next to
the repository as `../Plos One Submission`. Script 132 reads the original
annotation exports from `../../Data`.

The error analyses (74, 80) were originally run together with exploratory models
that are not reported in the paper. For this release they were restricted to the
paper's configurations; because the bootstrap intervals share one random stream
across models, the draws of the removed model that preceded scratch HARNet5 are
replayed (`REPLAY_AFTER` in `src/toddler_ar/error_analysis4.py`), so every
reported value is reproduced unchanged.

### Figures

`paper_tools/` holds the scripts that draw these manuscript figures from the
analysis outputs and the supporting data: the workflow and model schematics
(`render_methods_figures.py`), the sensor-placement signals (`render_placement_signals.py`,
which also needs the placement illustration `assets/figure2_placement.png` from
the manuscript folder), the paired signal examples (`render_full_context_signals.py`),
the segmentation figure (`render_extended_segmentation.py`) and the child-level
heat map (`render_seven_configuration_figures.py`). They are run with
`--paper <manuscript folder>` and, where they read study outputs,
`--project <repository folder>`.

### Shared code

`src/toddler_ar/` holds the shared library (timeline and resampling, features,
label maps, participant splits, HARNet, MS-TCN++ and MonoSelfPAB models,
training helpers and sequence metrics). Scripts 09, 10, 29, 30, 37 and 55 come
from development experiments; the LOSO scripts import their training and
inference functions, so they are included, but they are not run on their own
for the paper.

## Results

`results/` contains the aggregate result tables produced by the scripts above,
in folders named after each experiment, and [`results/RESULTS.md`](results/RESULTS.md),
a summary of all results generated from those tables by
`tools/build_results_summary.py`. Rows are limited to the eight
configurations reported in the paper, and files with one row per child were left
out: the child-level results are published, with pseudonymous child codes, as
S1–S6 Data with the article.

## Tests

```bash
pytest
```

Tests of the HARNet wrappers are skipped unless `third_party/ssl-wearables` is
present; two checks of study outputs are skipped without the restricted data.

## Changes from the analysis code used for the paper

Model code, training settings and evaluation are unchanged. For the public
release, upstream paths were pointed to `third_party/`, the participant ID used
as the default example subject in `11_prepare_tal_adapter.py` was removed (the
`--subject` option is now required), `57_prepare_four_group_data.py` gained
the `--timeline-only` option (its default run also rebuilds annotation files
for a development experiment that is not part of this release), the error
analyses 74 and 80 were restricted to the reported configurations as described
above (dropping the selection of example cases for an internal report from 74),
and tests that need the study outputs or upstream code now skip when those are absent.

## Licence

The code in this repository is released under the MIT Licence (see `LICENSE`).
Upstream repositories keep their own licences. The released HARNet5 weights are
derived from the OxWearables ssl-wearables checkpoint and are distributed under
the University of Oxford Academic Use Licence (non-commercial academic research).

## Citation

If you use this code or the trained models, please cite the paper (citation
details will be added on publication) and the upstream models:

* Yuan H, et al. Self-supervised learning for human activity recognition using
  700,000 person-days of wearable data. *npj Digit Med.* 2024;7:91.
* Li S, et al. MS-TCN++: Multi-stage temporal convolutional network for action
  segmentation. *IEEE Trans Pattern Anal Mach Intell.* 2023;45:6647–6658.
* Logacjov A, Bach K. Self-supervised learning with randomized cross-sensor
  masked reconstruction for human activity recognition. *Eng Appl Artif Intell.*
  2024;128:107478.

## Funding

This work was supported by the National Institutes of Health (R01HL155113).
