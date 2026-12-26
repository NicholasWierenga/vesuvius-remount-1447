# Why select PHerc. 841 for a second acquisition test?

**Recommendation.** Use the survey and partial zoom of [PHerc. 841](https://scrollprize.org/data_browser/PHerc0841). The [official final review](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/transforms/20260319124803-to-20250821151531-r2/final-review.json) accepted the nonlinear map but explicitly called for another look at uneven local agreement. The published pair also has three corresponding mesh grids, two with some coordinates outside the fine scan. This makes support and alignment separately testable.

## Acquisition and overlap

The [public catalogue](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.min.json), ETag `5091edcb31d26ac794083de5fd374e1e`, identifies separate ESRF scans on 19 and 21 July 2025. The later dates in the volume IDs identify reconstructions. Both volumes list [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

| Role | Acquisition | Volume | Nominal pitch | Selected image grid |
|---|---|---|---:|---|
| D · survey | 20250719115350 | [20250821151531](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json) | 9.366 µm | L0, 113 keV |
| F · zoom | 20250721195912 | [20260319124803](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/2/zarr.json) | 2.403 µm | L2, 9.612 µm, 77 keV |

F covers only about 36.34 mm of height. The near-matched working pitches permit inexpensive local paired blocks. Convert every reported target coordinate to F0. The [upstream coordinate convention](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/foundation/volume-registration/pipeline/volreg/cores/dense_correlation.py#L152-L172) includes half-sample offsets. An F2 pixel spans four F0 voxels per axis. A discrepancy reported in F0 units is not an observation at native zoom resolution.

The official [w00 revision-2 metadata](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20260319124803-2.403um-t2.tifxyz/meta.json) gives a minimum mapped Z of −645.57 F0 voxels. The [auto-grown 896 grid](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220214732-auto_grown_20260220144552896/mesh/20260220214732-on-20260319124803-2.403um-t2.tifxyz/meta.json) reaches −639.44. Those locations are beyond target support. A new warp cannot create missing data. [Villa issue 2650](https://github.com/ScrollPrize/villa/issues/2650) concerns the coordinate provenance of a separately curated render. That render is outside the study.

## Current controls and competition

| Source | What it establishes |
|---|---|
| [Official R2 fit](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/transforms/20260319124803-to-20250821151531-r2/fit/fit.json) and [merged dense pipeline](https://github.com/ScrollPrize/villa/pull/2505) | 330 fitted points. Of 67 public test patches, 43 were judged aligned, 11 partial, 10 negative and 3 uncertain. On the 43 aligned units the R2 median, P90 and maximum are 1.267, 2.910 and 8.012 F0 voxels. The worst public unit is p0086. |
| [ericnyt's atlas](https://github.com/ericnyt/vesuvius-volreg-130-atlas/tree/1cfe2501d32bed079cd22d89124fcf0f7d58a73d/transforms/PHerc0841/20260319124803-to-20250821151531-r2) | 297 fitted points and distinct forward and inverse nonlinear maps. On those same 43 public units its median is 1.422 F0 voxels and P90 is 2.338, with a maximum of 3.889. A credible alternative must address this stronger tail. |
| [ViewsEngineer’s report](https://qiita.com/ViewsEngineer/items/b26d3d75adc65e35e3de), [Villa PR 2374](https://github.com/ScrollPrize/villa/pull/2374) and [Yuichi’s map](https://github.com/yuichi916/vesuvius-9um-vs-2p4um/blob/8cea1b57ab014e7add46fbbc7784cecab59fcfda/transforms/pherc0841_2p403_to_9p366.json) | Existing automated affine and w00 comparison. The pull request closed without merging. The report's in-sample affine and mesh-normal measurements use different endpoints from this test. |
| [Hagh’s volume-align](https://github.com/hagh04/vesuvius-volume-align/tree/bf97380ab6bc77fed0927e3366cf658eac7c8b2b/results/validation) | Another publicly available affine control on the same pair. |

The official and atlas values above were recomputed from the [43 public line-up references](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/transforms/20260319124803-to-20250821151531-r2/holdout.json), using absolute D0 → F0 predictions including each complete inverse deformation. These are public diagnostic units. They cannot serve as new independent evidence.

Other plausible cross-pitch controls have smaller published tails in physical units. [PHerc. 814](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0814/transforms/20260309142202-to-20250804134230-r2/fit/fit.json) reports 5.83 µm at P90, and the 4.317 ↔ 2.215 µm [PHerc. 500P2](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/transforms/20250528085330-to-20250526151718-r2/fit/fit.json) pair reports 3.71 µm. PHerc. 841 reports 6.99 µm. The public test sets differ, so these rank investigation opportunities only. PHerc. 846A lacks published surface segments in the checked catalogue.

## Development evidence only

The [fixed pilot](pilot.csv) drew two pairs per height band from development cubes. The translation-blind FFT reference accepted 21 of 24. Two attempts were empty and one peaked on a boundary. The same 21 sites had usable grids. Official R2 median / P90 were 1.368 / 4.834 F0 voxels, versus 1.326 / 4.585 for the atlas. Both had median raw grid correlation near 0.917. The official bare affine gave 5.080 / 7.079, which shows why an affine-only comparison would overstate a new method's practical benefit.

The [original plan](PLAN.md) and [geometry allocation](ALLOCATION.json) separate development from evaluation and reserve. The [support rule](SENSITIVITY.md) excludes any raw zero from either 64³ input, retaining only 1 of 21 accepted pilot matches. A second [local positive-tap confirmation](CONFIRMATION.md) retained 15. Neither rule replaces a failed reference. The pilot is available to the fit team and cannot establish performance of the selected model.

Original CT data and public surfaces derive from Giorgio Angelotti et al., Vesuvius Challenge, *CT Scans of Herculaneum Papyri* (2026). [Data credit](https://scrollprize.org/data#how-to-cite) · [PHerc. 841 catalogue](https://scrollprize.org/data_browser/PHerc0841). The changes here are coordinate conversion, disjoint sampling, registration diagnostics and summary statistics, for noncommercial research.
