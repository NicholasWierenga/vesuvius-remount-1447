# Data, attribution and scope

## PHerc. 841

[PHerc. 841 at the Vesuvius Challenge](https://scrollprize.org/data_browser/PHerc0841) is held by the Biblioteca Nazionale di Napoli “Vittorio Emanuele III”, Officina dei Papiri Ercolanesi. Both acquisitions used here were made at ESRF Grenoble. The [dataset and citation page](https://scrollprize.org/data#how-to-cite) identifies the collection as *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, Vesuvius Challenge. Credit G. Angelotti, S. Parsons, S. Johnson, E. R. Dal Prà, J. Rudolph, P. Tafforeau, A. Mirone, P. Henderson, H. Schilling, F. McDonald, D. Josey, Y. Nader, C. S. Parker and W. B. Seales.

| Use | Scan | Volume | Energy | Pixel pitch |
|---|---|---|---:|---:|
| Survey D0 | 20250719115350 | 20250821151531 | 113 keV | 9.366 µm |
| Fine F0 | 20250721195912 | 20260319124803 | 77 keV | 2.403 µm |

The training and point-assessment images on the fine side use level 2 of F, with nominal spacing 9.612 µm. The [official R2 volume registration](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/transforms/20260319124803-to-20250821151531-r2/fit/transform.json) is a separate input. Its stored nonlinear terms are used in both directions. This software adds a fitted residual from spatially partitioned measurements on the survey and zoom. The two acquisitions, institutional source and credit apply to both the fitted weights and their evaluation.

The PHerc. 841 record lists [Creative Commons Attribution–NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/) for the data. Copyright © 2026 Vesuvius Challenge, subject to the specific asset notices. Treat the index `model.json`, the three `coeff-*.json` files, `support.json`, derived measurements, attempt summaries and figures under those **noncommercial** terms. Preserve credit, link the license and describe any changes when sharing adaptations. The supplied arrays contain transformed, fitted parameters. The support field reflects the geographic distribution of accepted calibration data. The [surface figures](surfaces/sections/README.md#data-credit-and-license) show derived CT sections and carry separate data credits. This package contains no raw CT blocks, inferred text or annotation volumes.

## Prior methods and code

- The [ScrollPrize Villa volume registration pipeline](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/foundation/volume-registration) defines the R2 convention. The code here evaluates the public model independently and does not modify upstream volumes.
- The external [ericnyt atlas](https://github.com/ericnyt/vesuvius-volreg-130-atlas/tree/1cfe2501d32bed079cd22d89124fcf0f7d58a73d), [yuichi916 registration](https://github.com/yuichi916/vesuvius-9um-vs-2p4um/tree/8cea1b57ab014e7add46fbbc7784cecab59fcfda) and [hagh04 registration](https://github.com/hagh04/vesuvius-volume-align/tree/bf97380ab6bc77fed0927e3366cf658eac7c8b2b) are comparators. Their records are obtained separately with hash checks. See the [development source list](training/alternatives/README.md) for exact files and licenses. None of their coefficients is blended into the released correction.
- [Villa's cross-frame dataset code](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/models/datasets/cross_frame_dataset.py) motivates the categorical transfer example. The example tests the label lookup step with generated classes. The full Villa training process was not run.
- The earlier PHerc. 1447 registration study informed the matching design and a thin-plate comparison. PHerc. 841 uses its own fit, data split, calibration and assessment. No PHerc. 1447 weights are applied here.

The [MIT license](LICENSE) covers original source code and original prose only. External records and dependencies retain their own terms. Codex AI agents designed and implemented the method, built the split and independent scoring code, ran the experiments and prepared this documentation. The separation between fitting and assessment refers to data access and a locked model. It does not imply external human replication, adoption or endorsement.
