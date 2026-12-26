# Calibrating two acquisitions of PHerc. 1447

## Which problem does this solve?

The original **A** and sharper **B** are two reconstructions of a single helical scan. **C** comes from a different scan after remounting the object. The difficult part here is local B → C transfer. The [same-exposure alignment issue](https://github.com/ScrollPrize/villa/issues/3139) and [HARMOS](https://github.com/AndreasHad04/vctomo-align) and [Carryover](https://github.com/vidigoat/carryover) address A ↔ B. [ckchmod](https://github.com/ckchmod/pherc1447-rescan) and [scroll-relink](https://github.com/milosontheGIT/scroll-relink) already provide mappings between A and C. Their work supplies strong starting points and controls. See [versions and sources](DATA.md).

Given a new B point, use the supplied B → C field directly. Given an A point, move into B first using a separately fitted A → B model. The fitted coefficients are the only data needed by the [point implementation](scrollphase/model.py) at run time. All coordinates and errors in the tables are level-zero voxel centers. Arrays are indexed in the reverse order.

## Selecting the calibration and test sites

The [fixed site list](sites.json) has 24 height bands. Each has 40 training, 8 development, 14 evaluation and 8 reserve locations. The original volume contributes a tissue mask from the coarse preview. Two prior maps predict a neighborhood in C and a third gives the corresponding B frame. The planner checks signal in the C preview, keeps distance from published landmark centers, and avoids reuse and adjacency of 64³ blocks within each frame. The [extra list](extra.json) adds 3,718 B and C training pairs, increasing sampling in five central height bands. Those extra blocks are at least four block indices away in the maximum coordinate difference from each development or test block in the same frame.

All measurements use the same site list across competing approaches. Both test groups cover the heights used for fitting. This is a spatial interpolation test on one scroll. It cannot measure transfer to another scroll, to an arbitrary remount or to the ends of this specimen.

Published landmarks and actual training windows do not always coincide. A post-selection audit found the A block at reserve site 20 inside a prior ckchmod calibration box. Its A reference failed local agreement, so it already contributed no A distance. Its B match and both raw CT grids remain in the study. No claim of complete independence from other methods' training data is made.

## Measuring locations for fitting

1. Use the prior transformations to locate the overlap of the two 64³ blocks. The [matcher](scrollphase/match.py) takes a regular grid at two-voxel spacing and keeps nonzero source measurements. It rejects small overlaps, low texture, unstable gradient systems or samples outside the target block.
2. Estimate a local translation on two smoothing scales with normalized contrast and an inverse compositional update. At each scale at most six updates fit the displacement. The acceptance criteria include correlation at least 0.64 and a shift smaller than five target voxels from the starting estimate. These gates favor sites that a prior roughly located.
3. Keep both accepted and rejected observations. Of 960 initial triples, 953 A → B and 778 B → C pairs passed. Another 3,651 of 3,718 dense B → C sites passed. Only the accepted pairs in those directions enter the deployed fit. The old → remount measurements in the initial log are diagnostic.

The first pass used coarse previews and published maps to guide sampling. The labels for these fits are local image measurements. No ink predictions, character labels, manual surface points or reference FFT results entered the fit.

## The fitted transform

**A → B.** Earlier work describes a periodic reconstruction difference associated with the helical acquisition. The original detector pitch is 1,050 rows per turn. The [implementation](scrollphase/model.py) uses eight harmonics of azimuth minus scan phase, damped close to the detector axis. It includes a radial trend, a radial and tangential coordinate conversion and a robust weighted fit. A separate affine and a linear radial basis interpolant account for the remaining smooth variation. This stage is used only for original-frame inputs. It does not impose that 1,050-row period on the remount.

**B → C.** Estimate the affine part by least squares. Fit a regularized thin-plate spline to the remaining displacement. Scale XYZ distances by (1, 1, 2) / 1000, using a shorter vertical correlation range. The smoothing multiplier at an accepted pair is (0.9 / correlation)⁴ clipped to 0.8–4. The B → C smoothing factor is 0.15. The A → B residual uses 1.4 and isotropic coordinates. See [fitting code](scrollphase/fit.py).

**Fast application.** Precompute the smooth fields on grids with XYZ spacing (192, 192, 112) for B → C and (272, 272, 224) for A → B. Each axis has two extra control positions at each end. Store cubic spline coefficients as float32 and evaluate the affine and helical terms separately. The numerical inverse initializes with the inverse affine and iterates up to ten times, rejecting a residual above 0.0001 voxels. Round-trip agreement checks numerical inversion alone. It cannot validate local accuracy. With `corrected=False` the low-level method disables only the B → C residual. The A → B stage is still used for A inputs.

## Independent measurement and controls

The [test plan](TEST_PLAN.md) fixes the model and sites. The [separate local estimator](independent/protocol.md) uses the published affine orientations to put the blocks on comparable axes. It estimates translation from a zero-padded, contrast-normalized FFT search and symmetric subvoxel refinement. It never reads the candidate, its predicted displacement or the earlier calibration measurements. Ambiguous, boundary and low-quality references are counted and excluded by a common rule for all methods.

- The main score is Euclidean distance to the accepted reference in C voxels. A single voxel corresponds to 8.139 µm. A small distance to an automated reference cannot certify the same sheet.
- The second score is Pearson correlation on a regular grid of raw source values and trilinear samples of C. It uses a shared in-bounds subset across all maps, including any destination zeros, and needs at least 100 samples with adequate variation. It does not depend on the FFT result.
- Six routes to C combine a B → A alignment and one of the two existing A → C mappings. The full spline is used where specified, including scroll-relink's inverse. The per-site best is a reference-dependent upper bound on the alternatives. The additional fixed comparator averages the two predicted destination coordinates. It needs no reference outcome at use time.
- [Scores and intervals](presentation/EVIDENCE.md) give denominators, paired differences, height-band checks, tails and losses. The A and B analyses share C blocks. They cannot be counted as independent replications.

## Additional controls

These post hoc checks use the same accepted test locations. Results were not used to change the released field. [All rows](results/ablation.csv) · [Script](ablation.py)

| B → C fit | Evaluation median | Reserve median |
|---|---:|---:|
| First 778 pairs, continuous spline before sampling | 0.314 | 0.298 |
| All 4,429 pairs, local affine with 40 neighbors | 0.323 | 0.305 |
| All 4,429 pairs, local spline with 40 neighbors | **0.202** | 0.214 |
| All 4,429 pairs, supplied grid | 0.203 | **0.212** |

The local spline is essentially tied. A user could use the calibration independently of the fitted grid. The main advantage of the grid is that each query avoids fitting a new local system. The comparison between sparse and dense versions also includes lattice approximation.

For original A coordinates, HARMOS followed by this B → C field gave medians of 0.355 and 0.314, compared with 0.361 and 0.344 for the supplied two-stage route. The supplied route had lower evaluation P90 (0.795 versus 0.918). Either route can still fail locally. Surface integrity is assessed [separately](COVERAGE.md). The [fixed reader check](reader/RESULTS.md) did not demonstrate an ink detection improvement.
