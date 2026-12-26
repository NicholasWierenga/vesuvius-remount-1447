# Reproduce the direct PHerc. 1447 comparison

Run from the root of a trusted Remount checkout containing this `refit/` directory and the [b536af14 reference files](https://github.com/NicholasWierenga/vesuvius-remount-1447/tree/b536af14114f92fdd0ae0af59dc9f5d690d797e5). The pinned registration source is a separate clean [scroll-relink checkout](https://github.com/milosontheGIT/scroll-relink/tree/8f84ca91150cd7cf9eed69a6edddf4a14f742add). The commands below use a private sibling folder named `../local`. Start with fresh outputs. Keep caches, images, coordinates, correspondences, site-level CSVs and fitted transforms outside the repository. See [data terms](../DATA.md) and [credits](PROVENANCE.md).

## 1. Offline tests and source verification

Use a fresh Python 3.12 environment. No GPU or Reader model is required. The dependency installation uses the public package index. The second and third commands below use no network or external checkout. They verify the software and consistency of the bundled summaries. Independent data reproduction requires the subsequent steps.

~~~sh
python -m pip install -r requirements.txt numcodecs==0.18.0 threadpoolctl==3.8.0
python -B -m pytest -q -p no:cacheprovider refit
python -B refit/verify_refit.py
~~~

If the matching upstream source is missing, acquire a separate checkout. Review the upstream registration modules before use. The preflight checks the Git revision, clean working tree and the loaded files' digests.

~~~sh
git clone https://github.com/milosontheGIT/scroll-relink.git ../scroll-relink
git -C ../scroll-relink checkout --detach 8f84ca91150cd7cf9eed69a6edddf4a14f742add
python -B refit/fit_direct.py --source ../scroll-relink
~~~

## 2. Make or reuse one direct fit

If the original private fit and cache already exist, skip the first command. Otherwise, the first command fetches public CT ranges, runs registration once and keeps the upstream diagnostic's cache. The second checks the frozen fit. The third runs both fields through the same diagnostic using only the retained cache. A nonstandard cache path must be given to both drivers with `--cache`.

~~~sh
python -B refit/fit_direct.py --source ../scroll-relink --out ../local/direct --run
python -B refit/fit_direct.py --verify --out ../local/direct
python -B refit/opponent_holdout.py --source ../scroll-relink --fit ../local/direct --out ../local/opponent.json
~~~

The JSON snapshot uses fixed B and moving C. Point transfer from B to C requires the full backward map, including the nonlinear term. The input hash is the SHA-256 of compact, sorted-key JSON with no line-ending dependence. See [the four output checks, settings and costs](DIRECT_FIT.md) and [the 80-window test](HOLDOUT.md). The historical fit took 615 seconds including its diagnostic and transferred 3.516 GB before overhead. Upstream precision, library versions, architecture or changing public inputs can change the digest. Keep divergent reruns separate. Do not bypass a mismatch when reporting exact reproduction.

## 3. Check the FFT, raw grids and normal direction

Prepare the main repository's reference data and CT cache, or reuse an existing one. The following three commands use anonymous public reads. The first obtains the pinned upstream transformations and HARMOS and Carryover source files. Inspect the downloaded Python before the local comparison. The two CT commands load all three native frames for the original splits. The new comparison uses B and C.

~~~sh
python -B -m scrollphase.compare --cache ../local/data --fetch-references
python -B -m scrollphase.cohort eval --cache ../local/data --workers 3
python -B -m scrollphase.cohort reserve --cache ../local/data --workers 3
~~~

The following runs offline. Its per-site files remain in `../local/replay`. It uses the original accepted and rejected FFT references, checks each decoded B and C block by SHA-256, recomputes raw correlations on the common mask, and reprojects the fixed normal profiles. The local spline comparison uses the same 4,429 previously measured calibration pairs. It does not perform another CT registration.

~~~sh
python -B refit/direct_replay.py --fit ../local/direct --data ../local/data --out ../local/replay
python -B refit/height_stats.py --replay ../local/replay --sites sites.json --footprints ../local/direct/footprints.json --output ../local/heights.json
python -B refit/profile_stats.py --sites surface/sites.json --surface ../local/replay/surface.csv --output ../local/profiles.json
~~~

[Original FFT regeneration](../REPRODUCE.md) and [profile regeneration](../surface/README.md) are separate, optional checks. The additional refit study uses the frozen files so every arm faces the same automated measurements. See [height methods](HEIGHT_STATS.md) and [coverage](replay_summary.json). The profile analysis resamples occupied 256³ A cells and repeats at 512³ with 10,000 draws, seed 1447. It computes pooled site medians and net threshold transitions, with all profiles in a sampled cell receiving the same multiplicity.

## 4. Regenerate the six texture grids, support masks and comparisons

The first command needs about 4.7 GB of public CT on a cold cache plus about 0.67 GB of local coordinates. It uses the [original acquisition and evaluation code](../texture-study/README.md). Subsequent commands use its private outputs without network access. Optional `--cache`, `--parent-data` and `--ink-chunks` overrides for existing CT caches must be passed consistently to both the original and additional texture scripts.

~~~sh
python -B texture-study/run_image.py --registration . --work ../local/texture --fetch --workers 3
python -B refit/overlap.py --fit ../local/direct --job ../local/texture/evaluation --out ../local/exposure
python -B refit/direct_texture.py --fit ../local/direct --texture ../local/texture --masks ../local/exposure/texture_masks.npz --out ../local
python -B refit/time_apply.py --queries ../local/texture/evaluation/queries --frozen ../local/direct/frozen.json --out ../local/apply_timing.json
~~~

The last command is an optional application-only timing. Timing values are machine-specific. See [sampling and replay](TEXTURE.md) and [exposure limitations](OVERLAP.md).

## 5. Check the external 48 and compare every summary

The first command retrieves the [pinned external inputs](../held-out-48/README.md), including separately credited code. The new comparison checks the original affine and spline discrepancies, uses the project's existing HARMOS point implementation, and scores all routes on the same points. It also checks the original spatial subsets and new direct-fit native overlap. An affine image of the A window gives a B support proxy. The external uncertainty calculation resamples twelve whole depth strata 20,000 times with seed 144748.

~~~sh
python -B held-out-48/evaluate48.py inputs --cache ../local/reference-48
python -B refit/external48.py --cache ../local/reference-48 --fit ../local/direct --output ../local/external48.json
python -B refit/verify_refit.py --work ../local
~~~

The final command compares seven regenerated reports with the bundled aggregates. It requires identical keys, counts, identities and sorted fit-window digests. The original unsorted read chronology is informational because parallel reads can finish in a different order. Floating-point metrics use absolute tolerance 10⁻⁸. The verifier never compares timings.

## Scope of the audit

This replay reused the editor's frozen fit, read trace and cache. It did not repeat the expensive full solve. A checked copy of the published source regenerated the entire texture study and every direct texture score from locally cached CT. Separate replays verified the original numerical records and the upstream holdout. Cold acquisition and the full solve in these new wrappers were not repeated. Scripts fail on absent required private files. Retain any partial cache and choose a fresh output path for a retried stage.
