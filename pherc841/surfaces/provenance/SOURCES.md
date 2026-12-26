# PHerc. 841 sources and rights

## Scans and surface geometry

Credit the Vesuvius Challenge, the European Synchrotron Radiation Facility (ESRF), Grenoble, and the Biblioteca Nazionale di Napoli “Vittorio Emanuele III”, Officina dei Papiri Ercolanesi. Credit also the scanning, reconstruction and surface segmentation contributors. No endorsement is implied.

[Dataset citation](https://scrollprize.org/data#how-to-cite) — G. Angelotti, S. Parsons, S. Johnson, E. R. Dal Prà, J. Rudolph, P. Tafforeau, A. Mirone, P. Henderson, H. Schilling, F. McDonald, D. Josey, Y. Nader, C. S. Parker and W. B. Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. Vesuvius Challenge. [Public data documentation](https://github.com/ScrollPrize/open-data#citation).

| Source | Scan ID | Volume ID | Level-zero voxel size |
|---|---|---|---|
| [Survey, 113 keV](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0/.zarray) | 20250719115350 | 20250821151531 | 9.366 µm |
| [Fine, 77 keV](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr/0/.zarray) | 20250721195912 | 20260319124803 | 2.403 µm |

The [official catalogue](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json) records the survey as the original volume for all three segments. The paired fine grids derive from the corresponding normalized survey geometry through the inverse of the revision-2 fine-to-survey registration. Agreement with these fine grids measures reproduction of that transfer. They provide no independent fine-scan reference for registration accuracy.

| Segment ID | Survey mesh header | Transferred fine mesh header |
|---|---|---|
| 20260220213127 | [9.366 µm](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20250821151531-9.366um.tifxyz/meta.json) | [2.403 µm, revision 2](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20260319124803-2.403um-t2.tifxyz/meta.json) |
| 20260220214732 | [9.366 µm](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220214732-auto_grown_20260220144552896/mesh/20260220214732-on-20250821151531-9.366um.tifxyz/meta.json) | [2.403 µm, revision 2](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220214732-auto_grown_20260220144552896/mesh/20260220214732-on-20260319124803-2.403um-t2.tifxyz/meta.json) |
| 20260221022814 | [9.366 µm](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260221022814-auto_grown_20260220174252405/mesh/20260221022814-on-20250821151531-9.366um.tifxyz/meta.json) | [2.403 µm, revision 2](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260221022814-auto_grown_20260220174252405/mesh/20260221022814-on-20260319124803-2.403um-t2.tifxyz/meta.json) |

## Registration sources

- [Official revision-2 transform](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/transforms/20260319124803-to-20250821151531-r2/fit/transform.json). The nonlinear map and the affine-only comparison use the same source record. Survey-to-fine queries reverse the published direction.
- [ericnyt, 297-anchor nonlinear transform and coordinate conventions](https://github.com/ericnyt/vesuvius-volreg-130-atlas/tree/1cfe2501d32bed079cd22d89124fcf0f7d58a73d). The [PHerc. 841 record](https://raw.githubusercontent.com/ericnyt/vesuvius-volreg-130-atlas/1cfe2501d32bed079cd22d89124fcf0f7d58a73d/transforms/PHerc0841/20260319124803-to-20250821151531-r2/fit/transform.json) names the fine-to-survey direction. Use the supplied fixed-to-moving deformation for survey-to-fine transfer. [MIT license, © 2026 ericnyt](https://github.com/ericnyt/vesuvius-volreg-130-atlas/blob/1cfe2501d32bed079cd22d89124fcf0f7d58a73d/LICENSE).
- [yuichi916, fine-to-survey affine](https://github.com/yuichi916/vesuvius-9um-vs-2p4um/blob/8cea1b57ab014e7add46fbbc7784cecab59fcfda/transforms/pherc0841_2p403_to_9p366.json). See the [documented moving and fixed inputs](https://github.com/ScrollPrize/villa/pull/2374). [MIT license, © 2026 yuichi916](https://github.com/yuichi916/vesuvius-9um-vs-2p4um/blob/8cea1b57ab014e7add46fbbc7784cecab59fcfda/LICENSE).
- [hagh04 and contributors, bidirectional affine record](https://github.com/hagh04/vesuvius-volume-align/blob/bf97380ab6bc77fed0927e3366cf658eac7c8b2b/results/validation/PHerc0841_20260319124803-to-20250821151531.volume_transforms.json). The file identifies both source and destination volume IDs. [MIT license, © 2026 vesuvius-volume-align contributors](https://github.com/hagh04/vesuvius-volume-align/blob/bf97380ab6bc77fed0927e3366cf658eac7c8b2b/LICENSE).

[Upstream software snapshot](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99) — see the [volume registration tools](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/foundation/volume-registration) for the original fixed/moving workflow and [Volume Cartographer](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer) for TIFXYZ geometry and surface rendering. Consult the license notices in each source directory before reusing that code.

## Reuse

The two volume records identify [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the [bucket license](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt) and [asset-specific exceptions](https://scrollprize.org/data#licenses). The cross-sections in this study adapt the original scans by local sampling, interpolation and comparison overlays. Transformed meshes modify the source coordinates. Keep attribution with these adaptations. Credit the data sources and contributors above, identify the changes, retain applicable notices and license links, and limit reuse to noncommercial purposes under those terms. Do not add restrictions that prevent permitted reuse.

The software licenses linked above cover their respective software. They do not replace the source-data terms. Retain the relevant copyright and permission notices with any redistributed copies or substantial portions of that software. The references here identify upstream materials without granting new rights to them.
