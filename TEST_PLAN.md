# Separate-acquisition test plan

**Frozen December 25, 2026, before loading the evaluation and reserve blocks for the fit or reviewer.** The site manifest is shared across all methods. One volume of PHerc. 1447 has two reconstructions, the other is a true remount.

- A is 20250521151220 (116 keV, original).
- B is 20261223155235 (116 keV, corrected reconstruction).
- C is 20261223111419 (99 keV, remounted specimen).
- Primary comparison is B → C. Secondary is A → C. Distances are Euclidean at level zero in C voxels of 8.139 µm. All maps use XYZ. Array indexing is ZYX.
- The 8.640 µm helical error has already been addressed in HARMOS and Carryover. This project asks whether matching B directly to C improves transfer to the separate acquisition. A discrepancy with an automated local correspondence is a proxy, not a physical ground-truth error.

## Scope

A 24-band design selects disjoint triples of tissue blocks on the coarse preview and a consensus of two existing priors. Each triple has three 64³ native CT blocks. Previews span the whole object. Reference-map calibration points help choose and coarsely center the pairs. Neither correspondence labels nor high-resolution readings come from those maps. Some overlap with comparison methods' other inputs is possible.

- sites.json SHA-256 `ab4baaf2f4511ef0ecb99a5ffa8745847d6f8840e408f366837adffa6333be8b` fixes 960 training, 192 development, 336 evaluation and 192 reserve triples.
- 3,718 additional B→C calibration pairs improve density, especially near the three published windings. No extra calibration block may reuse or immediately neighbor a reserved block. Fit thresholds and lattice resolution were selected during development. The additional pairs have no bearing on test-set size.
- Candidate pherc1447.npz SHA-256 `a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1`. A→B uses an angular correction with a smooth field from 953 pairs. B→C uses an anisotropic fitted displacement field from 4,429 pairs. No ink predictions, surfaces, or labels entered either fit.
- A→C comparisons use the full ckchmod/pherc1447-rescan and milosontheGIT/scroll-relink maps including the latter's inverse spline. B→C routes through A use HARMOS, Carryover and the affine from scroll-relink, each combined with both remount maps. Also compare against the most accurate of these six compositions per site, an optimistic bound rather than a runnable competitor.
- Primary evidence is median and 90th percentile displacement at independent FFT correspondences. Report all sites, failed matches and thresholds, points over one and two voxels, and corresponding paired wins. Confirm on reserve without tuning. Never use reserved data to select model variants.
- Secondary evidence is raw paired CT correlation under the actual transform on a shared source grid with the same destination support, before looking at any local match result. Include source tissue only, without intensity remapping and with linear interpolation of C. Require shared in-bounds support and variation in both signals. Do not discard distinct hard sites based on which result wins.
- Additional checks cover inverse consistency, mesh validity, tissue height, and the effect on an independent ink pipeline. A whole-scroll result, human judgment, or new text is not established by this test.
