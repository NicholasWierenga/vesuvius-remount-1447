# Sources, attribution and permitted use

For the separate A → C comparison, see the [scrollread reproduction notes](scrollread-fit/README.md), [study notices](scancheck/NOTICE.md) and [image comparison](refit/sections/README.md). Only original scripts and derived evidence are provided for those experiments. External dependency licenses remain in effect.

This page describes the PHerc. 1447 study. The [direct comparison](refit/PROVENANCE.md), [same-landmark analysis](fairfit/REPLAY.md#credits-and-use) and [HARMOS interface](hybrid/NOTICE.md) identify their additional sources. The direct comparison chart summarizes changes to CT alignment and surface texture, derived from the PHerc. 1447 sources below and shared under CC BY-NC 4.0. The [PHerc. 841 material](pherc841/SOURCES.md) comes from a separate pair of acquisitions with separate credits and terms.

Original code and documentation are released under the [MIT License](LICENSE). The reader companion has additional [license notices](reader/NOTICE.md). The code license does not convey rights in datasets, fitted data products or other authors' materials.

## PHerc. 1447

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. Vesuvius Challenge, 2026. [Dataset citation](https://github.com/ScrollPrize/open-data#citation) · [Catalog and acknowledgments](https://scrollprize.org/data#how-to-cite)

The papyrus is held at the Biblioteca Nazionale di Napoli “Vittorio Emanuele III”, Officina dei Papiri Ercolanesi. Scanning took place at ESRF in Grenoble. Credit the Vesuvius Challenge, its CT and reconstruction teams, the public tracing and segmentation contributors, the library and ESRF. No endorsement is implied.

All CT volumes used here come from the [open AWS collection](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/) for [PHerc. 1447](https://scrollprize.org/data_browser/PHerc1447), accessed 25–26 December 2026. See the [bucket notice](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Respect the [challenge disclosure terms](https://scrollprize.org/faq) and applicable source terms.

| Frame | Scan ID | Reconstruction | Pitch and energy |
|---|---|---|---|
| A | 20250509011039 | [20250521151220](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json) | 8.640 µm, 116 keV |
| B | 20250509011039 | [20261223155235](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json) | 8.640 µm, 116 keV |
| C | 20261205165557 | [20261223111419](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json) | 8.139 µm, 99 keV |

The [volume reader](scroll1447/volumes.py) identifies exact keys, including the level-5 preview from the original A pyramid. The [manifest](transferred/manifest.json) lists exact segment bundle URLs and input digests. [Mesh reproduction](reproduce_meshes.py) can print each requested file URL.

## What changed

The following data-derived materials are shared for noncommercial research under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Credit the sources above, retain their notices and describe further changes when sharing.

- `sites.json`, `extra.json`, `calibration/` and `scrollphase/pherc1447.npz` contain selected block addresses, measured correspondence vectors, diagnostics and fitted coefficients. The released fit can be rebuilt offline from the correspondence logs.
- `transferred/` contains six tifxyz grids. Point coordinates, bounding boxes, raster scales and provenance refer to the remount. Original holes and indices were retained. The [geometry report](COVERAGE.md) describes source limitations.
- Numeric results, support descriptors, derived tables and figures document tests on these volumes. Images of the CT show local sections, trilinear resampling, magnification, overlays or intensity profiles. See the [section notes](sections/README.md) and [mesh profile test](surface/README.md) for coordinates, scales and changes.
- The [reader experiment](reader/README.md) publishes code and aggregate numbers. No Reader weights, ink labels, model output images, transcriptions or raw CT stacks are distributed. Its [source notices](reader/NOTICE.md) credit Youssef Nader's annotated grids, the Reader v3 authors and all adapted code.
- The [fixed-position image experiment](texture-study/NOTICE.md) compares filtered CT neighborhoods and shows paired sections. Its adapted HARMOS code retains its MIT notice. The [external check](held-out-48/README.md) measures the maps against the published automated matches from ckchmod. The upstream data are retrieved separately.

## Reference transformations and implementation

The calibration and benchmark use these pinned sources. Check the indicated upstream terms when using them. The comparison command downloads the external materials separately and verifies [SHA-256 digests](scrollphase/compare.py) before use. The downstream companion contains separately credited MIT code.

- [ckchmod/pherc1447-rescan](https://github.com/ckchmod/pherc1447-rescan/tree/41f68c30369d59a1ebe22be5f2edf26c4bb0a126) provides a full original-to-remount fit and diagnostics. Its landmarks and predictions help initialize training neighborhoods.
- [milosontheGIT/scroll-relink](https://github.com/milosontheGIT/scroll-relink/tree/8f84ca91150cd7cf9eed69a6edddf4a14f742add) supplies a sharper-to-original affine and a remount-to-original map with inverse deformation. The prior also supports transfer of meshes. Its published data have separate noncommercial terms.
- [Andreas Hadjinicolaou's HARMOS](https://github.com/AndreasHad04/vctomo-align/tree/a257f104a8124a20679e09ee5203cf07704103d5) and [Carryover](https://github.com/vidigoat/carryover/tree/51ed521c466ce2a9386875439148a03a86cfe690) align alternate reconstructions of the 116 keV scan. We compare their full point transformations. The helical issue and these alignments predate this work.
- [ScrollPrize/villa](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader) specifies the geometry convention used for comparison. The project uses independently implemented Python I/O. The original C++ tools are external.
- The package name `scrollphase` here describes the internal registration implementation. This work is unrelated to [sa6ag9's earlier Scrollphase gap-reconnection tool](https://github.com/ScrollPrize/villa/pull/3136).

The supplied software, reports and validation runs were developed by Codex AI agents. Separate implementations and numerical checks do not constitute independent human review.
