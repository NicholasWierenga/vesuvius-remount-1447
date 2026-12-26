# Frozen local texture test on PHerc1447 surfaces

26 December 2026 UTC, before computing image scores or viewing any sections in this study. This is supplementary use evidence for ScrollPhase. Prior volume-block, development and downstream ink results are already known. No model fitting, map selection, brightness fitting, offset estimation, image search, text analysis or normal-residual measurement here. The parallel study reserves odd spatial parity.

## Population

Use exactly the six original 8.64 µm TIFXYZ meshes pinned by ScrollPhase reproduce_meshes.py, in its order. Use only stored native A vertices with a central stencil, finite nondegenerate frame, even sum of floor(XYZ / 256), and minimum distance to all 256-cell faces ≥16 A voxels. Candidate counts in order are 4356, 7172, 8591, 23548, 24482 and 25587. No interpolated meshes or ink inputs.

In each native frame keep only centers farther than 64 voxels in Chebyshev distance from all corresponding nominal attempted sites in sites.json and extra.json, including training, development, evaluation and reserve. Evaluate the B screen at both HARMOS(A) and the ScrollPhase A→B intermediate and the C screen on all five routes simultaneously. This gives a guard beyond nominal 64³ blocks, the patch radius and trilinear support. Also report a stricter >114-voxel sensitivity on the same sampled IDs. No guarantee of separation from training data of prior maps. Do not score patches extending more than 30 native voxels from their own center; report such exclusions before scoring.

Select up to 256 vertices per mesh with a fixed per-mesh NumPy default_rng permutation, seed 144700+mesh index (0 through 5). Visit one surviving point per occupied A 256³ cell before taking seconds, then thirds, preserving permutation order within a round. No reallocation if a mesh has fewer survivors. This samples densely within a patch but does not claim complete surface coverage.

## Patch and routes

At each selected vertex, define U along the centered mesh-column derivative, N along column cross row derivative and V=N cross U, all unit length. Lay out 9 × 17 × 17 points on N,V,U offsets [−4,4] × [−8,8] × [−8,8] at 8.64 µm steps centered at that actual A vertex. Map every position individually. Interpolate native level-zero byte arrays trilinearly in float. No constant displacement, global affine approximation, target-specific patch rotation or recentering.

The primary image is A (20250521151220). The secondary source is B (20261223155235, 116 keV reconstruction of A) at HARMOS version 2 point coordinates. Both compare to C (20261223111419, 99 keV) under full forward ckchmod, inverse scroll-relink including its inverse spline, pointwise arithmetic mean of those C coordinates, full ScrollPhase from A, and HARMOS A→B followed by ScrollPhase from B. All transformations share the same A locations. This is not evidence from two independent source acquisitions. The B source shares an input transformation with the hybrid. C is the independently remounted acquisition.

## Scores and inference

Primary metric V is zero-shift NCC over all 9 × 11 × 11 samples of an in-plane bandpass. Define G as separable valid convolution across each tangent dimension by [1,2,1]/4. Compare G(X) with a two-pixel rim removed minus G(G(G(X))). No convolution across the normal dimension. Use one centering and variance normalization over the whole bandpass vector. Secondary T averages nine planes before filtering and correlating, and raw correlates all 2,601 original intensities. No search for favorable bands, layers or spatial lags. Keep masked CT zeros in valid voxels. Enforce full trilinear support throughout the patch. Reject non-finite vectors and standard deviation ≤1e-8. Use common IDs across sources and methods within each endpoint. Report all failed counts and both sources. Code hash for patch_ncc.py d4aa98ef2ea796f154eb946c36e4d9a20e09edfc80d3f09fb8ca5d4fa0b1f534.

Use equal-weight arithmetic means of the six per-mesh mean correlations, with per-mesh outcomes and a leave-one-mesh-out sensitivity. The primary family is A against C, V, ScrollPhase minus each of relink, ck, average and hybrid, with no comparison discarded. Use 2,000 draws with seed 4, resampling occupied 256³ A-space cells globally across all six meshes, sharing multiplicities across methods. Exclude and report draws missing a complete mesh. Report marginal percentile intervals as well as approximate simultaneous 95% bands from the maximum standardized deviation across the four contrasts. Repeat at 512³ and include a unique-cell-weighted comparison. The B, T, raw and stricter-exclusion results are descriptive. Correlation is sensitive to scan contrast, blur and local texture. This within-scroll test cannot establish geometric truth, legibility, generalization or competition eligibility.

## Real cross sections

Use the first sampled center of each mesh, selected before seeing images or scores. Do not replace it. Display one actual U,N section with V=0 at 65 × 33 points spaced by 0.4 A voxels (3.456 µm) from −12.8 to 12.8 on U and −6.4 to 6.4 on N. Show source A, C under average, and C under ScrollPhase at identical output locations with a common 0–255 grayscale and integer nearest enlargement. No smoothing, montage of adjacent slices, score-based selection or text-bearing images.
