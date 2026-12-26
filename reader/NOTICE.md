# PHerc1447 registration companion credits

The [project license](LICENSE) covers the companion software. Reproduction uses separately obtained CT volumes, annotations, transforms and a Reader v3 checkpoint. Their respective terms apply. The companion distributes code and aggregate results only.

## CT and annotations

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales. [Vesuvius Challenge - CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite). Vesuvius Challenge. [Open data](https://github.com/ScrollPrize/open-data) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

The companion resamples [PHerc1447](https://scrollprize.org/data_browser/PHerc1447) volumes 20250521151220, 20261223155235 and 20261223111419 into 28-layer panels on Youssef Nader’s [w058 and w060 surfaces](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317). The surface coordinates, refined ink labels and certainty masks are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The comparison uses only pixels inside the certainty masks. [Inkbench](https://github.com/inksweep/inkbench/blob/b391e2f94dc5564f9c7abe939f6f4030c15652ac/docs/benchmarks.md) documents model assistance in label refinement.

## Reader and registration sources

- Domenico Russo’s [Reader v3 checkpoint](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) is marked MIT. The network adapter in `reader.py` adapts [scrollread’s nets.py](https://github.com/phantom755/scrollread/blob/f167a1db886796084370361e2ea4011c3ff731ba/scrollread/nets.py).
- `harmos.py` extracts the point transformation helper from Andreas Hadjinicolaou’s [HARMOS align.py](https://github.com/AndreasHad04/vctomo-align/blob/a257f104a8124a20679e09ee5203cf07704103d5/align.py). [HARMOS](https://github.com/AndreasHad04/vctomo-align/tree/a257f104a8124a20679e09ee5203cf07704103d5) specifies MIT for both its code and its fitted transforms. The companion evaluates the full version 2 point mapping for VCTomo.
- The four panel bounds and scoring conventions follow [vctomo-ink](https://github.com/keethesh/vctomo-ink/tree/2ebb4ec429808a4f546ca1aad31b0d3d50d42a61). Its reference pipeline used [Villa ink detection](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection). The companion implements its own volume sampling and inference loop.
- [scroll-relink](https://github.com/milosontheGIT/scroll-relink/tree/8f84ca91150cd7cf9eed69a6edddf4a14f742add) publishes its code under MIT and its transforms under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The companion applies the inverse mappings to the original grid. ScrollPhase software and model files are supplied separately under their own terms.

## Third-party MIT notices

The following notices apply in order to scrollread, HARMOS, vctomo-ink, Villa and scroll-relink. All five use the same permission and warranty text.

MIT License

Copyright (c) 2026 scrollread contributors

Copyright (c) 2026 Andreas Hadjinicolaou

Copyright (c) 2026 FLIP contributors

Copyright (c) 2024 Vesuvius Challenge

Copyright (c) 2026 the scroll-relink authors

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
