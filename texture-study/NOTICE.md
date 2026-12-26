# PHerc1447 surface comparison credits

The numeric results and six CT cross-section comparisons are adaptations of Vesuvius Challenge data, shared under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Retain attribution and indicate further changes. The Remount1447 MIT license covers original code and documentation. See the host checkout’s `DATA.md` for the full data notice.

## Source data

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales. [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://github.com/ScrollPrize/open-data#citation). Vesuvius Challenge, 2026.

[PHerc1447](https://scrollprize.org/data_browser/PHerc1447) is held by the Biblioteca Nazionale di Napoli “Vittorio Emanuele III”, Officina dei Papiri Ercolanesi. Scanning took place at ESRF in Grenoble. Credit the library, ESRF, the Vesuvius Challenge scanning and reconstruction teams, and the public tracing and segmentation contributors. No endorsement is implied. The three level-zero grids and six original TIFXYZ surfaces come from the [public AWS collection](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/) under its [data notice](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt).

| Grid | Acquisition | Reconstruction | Native pitch |
|---|---|---|---|
| A, original | 20250509011039, 116 keV | [20250521151220](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0/.zarray) | 8.640 µm |
| B, VCTomo | Same acquisition as A | [20261223155235](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json) | 8.640 µm |
| C, remounted | 20261205165557, 99 keV | [20261223111419](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json) | 8.139 µm |

## Changes and reference maps

The [six original meshes](grids/source_grids.py) define local tangent and normal axes. Numeric comparisons use trilinearly resampled patches from A and B against C. Each displayed U–N section uses the first selected vertex of one mesh, with V fixed at zero. The same 65 × 33 positions at 3.456 µm spacing show A and two samplings of C. One averages the public coordinate predictions before sampling. The other uses ScrollPhase. The figure rounds to a common 0–255 grayscale, repeats pixels eightfold and adds labels, center ticks and a scale bar. The finer display grid does not increase CT resolution.

For A to C, the comparison uses [ckchmod’s forward transfer](https://github.com/ckchmod/pherc1447-rescan/tree/41f68c30369d59a1ebe22be5f2edf26c4bb0a126) and [scroll-relink’s inverse transfer](https://github.com/milosontheGIT/scroll-relink/tree/8f84ca91150cd7cf9eed69a6edddf4a14f742add). It uses [HARMOS](https://github.com/AndreasHad04/vctomo-align/tree/a257f104a8124a20679e09ee5203cf07704103d5) for A to B. These external calibration files are obtained separately. Their upstream terms apply. The packet adapts the HARMOS version 2 point helper from [align.py](https://github.com/AndreasHad04/vctomo-align/blob/a257f104a8124a20679e09ee5203cf07704103d5/align.py) in [lib/harmos.py](lib/harmos.py).

MIT License

Copyright (c) 2026 Andreas Hadjinicolaou

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
