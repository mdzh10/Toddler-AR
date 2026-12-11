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
* unit tests (`tests/`).

The trained weights are published as a release asset (see [`weights/README.md`](weights/README.md)).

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
python inference/predict.py --input my_recording.csv --sampling-rate 100 --output results/my_recording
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
<!-- TODO before release: add the MS-TCN++ on raw acceleration configuration (Experiment 149) -->

Scripts 60, 60b and 60c read their folders from environment variables:

```bash
export EXP60_PROJECT=$PWD
export EXP60_INPUTS=60_classical_four_class_loso/inputs
export EXP60_OUT=60_classical_four_class_loso/out
export EXP60_RESULTS=60_classical_four_class_loso/results
export EXP60_FOLDS=03_subject_splits/outer_folds.csv
```

`run_68_harnet5_pretraining_ablation.py` is a Windows-only wrapper that runs 68,
68b and 69 in sequence; on other systems run those scripts directly.

### 3. Comparisons

| Analysis | Script | Output |
|---|---|---|
| Comparison of the feature-based and pretrained models (Friedman test, pairwise Wilcoxon signed-rank tests with Holm correction, participant bootstrap) | `64_compare_four_class_loso.py` | `64_four_class_loso_comparison/` |
| Pretrained versus scratch HARNet5 | `69_compare_harnet5_pretraining_loso.py` | `69_harnet5_pretraining_loso_comparison/` |

### Shared code

`src/toddler_ar/` holds the shared library (timeline and resampling, features,
label maps, participant splits, HARNet, MS-TCN++ and MonoSelfPAB models,
training helpers and sequence metrics). Scripts 09, 10, 29, 30, 37 and 55 come
from development experiments; the LOSO scripts import their training and
inference functions, so they are included, but they are not run on their own
for the paper.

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
for a development experiment that is not part of this release), and tests that
need the study outputs or upstream code now skip when those are absent.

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
