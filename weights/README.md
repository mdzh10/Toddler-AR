# Trained model weights

**The trained weights are not yet available. They will be released later** as a GitHub
release asset (`toddler-ar-weights-v1.zip`, about 0.9 GB) rather than in git, because the
models are too large for the repository. This page describes the files and how to use them once they are
released.

After the release:

1. Download the weight archive from the
   [Releases page](https://github.com/mdzh10/Toddler-AR/releases). If it comes in parts
   (`…-part1-of-4.zip` … `…-part4-of-4.zip`), download all of them.
2. Put the `.zip` file(s) in this folder. `python app/launch.py` (or `app/segment_files.py`)
   unpacks them the first time it runs, so that this folder contains `manifest.json` and
   `fold_01/` … `fold_48/`. Nothing is unpacked again on later starts. You can also unzip all
   parts yourself, directly into this folder (not into one subfolder per zip file); the zip
   files can be deleted once they are unpacked.

Git ignores everything in this folder except this README, so neither the archives nor the
unpacked files can be committed by mistake.

```
weights/
├── manifest.json          architecture, preprocessing and SHA-256 of every file
├── fold_01/
│   ├── harnet5.pt         fine-tuned HARNet5 (encoder + classification head)
│   └── mstcnpp.pt         MS-TCN++ trained on that HARNet5's embeddings
├── fold_02/
└── ...
```

## What the files are

Each fold is the final model pair from one leave-one-subject-out fold of the
paper (Experiments 61 and 62): HARNet5 and MS-TCN++, trained on 47 of the 48
children. The files hold model parameters only; participant identifiers and
training metadata were removed with `tools/export_release_weights.py`, and
folds are numbered rather than named after participants.

`inference/predict.py` and the Toddler Activity Recognition app in `app/` use
HARNet5 + MS-TCN++ and average the class probabilities of all folds present by
default (`--folds` selects a subset). Averaging over folds is an implementation
choice for applying the models to new recordings; the paper evaluated each fold
model only on its own held-out child.

## Licence

The HARNet5 weights are fine-tuned from the OxWearables ssl-wearables
checkpoint and will therefore be distributed under the University of Oxford
Academic Use Licence: non-commercial academic research only, and the same
conditions apply to anyone who receives them. Copyright © 2022, University of
Oxford. See `third_party/README.md`.

## Preparing the release (for the authors)

On the computer holding the Experiment 61 and 62 outputs:

```bash
python tools/export_release_weights.py --project-root "<analysis folder>" \
    --upstream third_party/ssl-wearables --output weights_release \
    --private-mapping "<somewhere outside the repository>/fold_mapping.csv"
```

Zip the contents of `weights_release` (files at the top level of the archive) as
`toddler-ar-weights-v1.zip`, or split them over several archives named
`…-part1-of-N.zip` … `…-partN-of-N.zip`, and attach them to a GitHub release
(single assets up to 2 GB are allowed) or deposit them on Zenodo.
