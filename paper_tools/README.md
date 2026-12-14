# Manuscript figures

The scripts in this folder draw the figures of the paper. Run them from the repository root after
the analyses (steps A to C of "Run the experiments" in the [main README](../README.md)).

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
