# Upstream code (not included)

The models build on code and pretrained weights published by other groups. They
are not redistributed here; clone each into this folder at the commit used in
the paper and follow its own licence.

| Needed for | Repository | Commit | Place at |
|---|---|---|---|
| HARNet5 (training and inference) | [OxWearables/ssl-wearables](https://github.com/OxWearables/ssl-wearables) | `150550ea5d41800229c95e36f88f5bf0d2e7cf04` | `third_party/ssl-wearables` |
| Annotated block files (script 11) | [mariusbock/tal_for_har](https://github.com/mariusbock/tal_for_har) | `c0a14d2bbd950194ca698f12f3b86f374261b518` | `11_tal_repository_adapter_audit/third_party/tal_for_har` |
| MonoSelfPAB (script 63) | [ntnu-ai-lab/SelfPAB](https://github.com/ntnu-ai-lab/SelfPAB) | see below | `36_monoselfpab_compatibility_audit/upstream/SelfPAB` |

MS-TCN++ ([sj-li/MS-TCN2](https://github.com/sj-li/MS-TCN2), commit
`f423a9e65f4ccb1cd7322eb9f94946a19e787993`) is re-implemented in
`src/toddler_ar/deep_models.py` and does not need to be cloned.

## Pretrained models

Two configurations start from models pretrained by other groups on large unlabeled adult
accelerometry datasets. Their weights are published by their authors:

| Model | Pretraining data | Pretrained weights | Used by |
|---|---|---|---|
| HARNet5 ([OxWearables/ssl-wearables](https://github.com/OxWearables/ssl-wearables); Yuan et al., 2024) | More than 700,000 person-days of wrist accelerometry from over 100,000 UK Biobank participants, multi-task self-supervised learning | [`model_check_point/mtl_5_best.mdl`](https://github.com/OxWearables/ssl-wearables/blob/150550ea5d41800229c95e36f88f5bf0d2e7cf04/model_check_point/mtl_5_best.mdl) at commit `150550e`; also available with `torch.hub.load("OxWearables/ssl-wearables", "harnet5", class_num=5, pretrained=True)` | HARNet5, pretrained; HARNet5 + MS-TCN++ (scripts 61, 62, 89) |
| MonoSelfPAB ([ntnu-ai-lab/SelfPAB](https://github.com/ntnu-ai-lab/SelfPAB); Logacjov and Bach, 2024) | Unlabeled accelerometer recordings from the HUNT4 study, self-supervised masked reconstruction | [`params/MonoSelfPAB_upstream/upstream_model.ckpt`](https://github.com/ntnu-ai-lab/SelfPAB/blob/main/params/MonoSelfPAB_upstream/upstream_model.ckpt) (Git LFS) | MonoSelfPAB (script 63) |

HARNet5 from scratch and MS-TCN++ on raw acceleration use no pretrained weights. The pretrained
weights are the starting point for training; the weights of the models trained in this study will
be released later (see [`../weights/README.md`](../weights/README.md)).

If you use these pretrained weights, cite their original publications:

* Yuan H, Chan S, Creagh AP, Tong C, Acquah A, Clifton DA, et al. Self-supervised learning for
  human activity recognition using 700,000 person-days of wearable data. *npj Digit Med.*
  2024;7:91.
* Logacjov A, Bach K. Self-supervised learning with randomized cross-sensor masked
  reconstruction for human activity recognition. *Eng Appl Artif Intell.* 2024;128:107478.

## HARNet5

```bash
git clone https://github.com/OxWearables/ssl-wearables third_party/ssl-wearables
git -C third_party/ssl-wearables checkout 150550ea5d41800229c95e36f88f5bf0d2e7cf04
```

The pretrained checkpoint `model_check_point/mtl_5_best.mdl` is part of that
repository. Training scripts check its SHA-256
(`74ffaefbafb467b7253d121ef71fe734ee03bc802ba33c33a6aa1aef7f91de5e`).
Inference with the released fine-tuned weights only needs the architecture file
`sslearning/models/accNet.py` from the same checkout.

ssl-wearables is distributed under the University of Oxford Academic Use
Licence (non-commercial research use). Copyright © 2022, University of Oxford.

## TAL for HAR

`scripts/11_prepare_tal_adapter.py` reads the `wear_loso.yaml` baseline
configurations of this repository to write the annotated-block files that the
leave-one-subject-out experiments use to define contiguous recording blocks.

## SelfPAB

Script 63 expects the SelfPAB repository, with the released MonoSelfPAB checkpoint and
the HUNT4 normalization parameters, at

```
36_monoselfpab_compatibility_audit/upstream/SelfPAB/params/MonoSelfPAB_upstream/upstream_model.ckpt
36_monoselfpab_compatibility_audit/upstream/SelfPAB/params/norm_params/HUNT4_B/normalization_params_STFT_feats78_seqlen599/{mean,std}.csv
```

The checkpoint (about 790 MB) is stored with Git LFS, so install
[Git LFS](https://git-lfs.com) before cloning:

```bash
git lfs install
git clone https://github.com/ntnu-ai-lab/SelfPAB 36_monoselfpab_compatibility_audit/upstream/SelfPAB
git -C 36_monoselfpab_compatibility_audit/upstream/SelfPAB lfs pull
```

Without Git LFS, `upstream_model.ckpt` is a 134-byte pointer file instead of the model.
The Git LFS object of the released checkpoint has SHA-256
`10d2dfe50b6e805b91b0ce70f75f2083381d37e4861ec6e2007924efcf8646c5`. SelfPAB is released
under the MIT licence.
