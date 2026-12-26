# Local replay and operator checks

This addendum compares native A→C maps on existing PHerc. 1447 observations. It contains no CT, learned weights, calibration fields or individual matches. No fitting, network fallback or extra search occurs during evaluation. Read [the locked protocol](PROTOCOL.md), [the paired plan](PAIRED_PLAN.md) and [coverage rules](EXPOSURE.md). The initial comparisons were already known before the challenger was added.

## Two checks before trusting a coordinate

Start with an identified original-scan point in A, native 8.640 µm XYZ voxel centers, from reconstruction 20250521151220. The target C reconstruction is 20261223111419 at 8.139 µm. The alternate VCTomo reconstruction B is a different source. A saved Move has **no source or target identifiers**. Confirm that the supplied archive came from the canonical PHerc1447 second-scan fit and that the digest came from its independent record.

For an existing private numeric XYZ array of shape (..., 3), the following example reads a verified local archive. Run in this addendum directory using PowerShell, a Python 3.12 environment with NumPy and SciPy, and a local Git checkout containing [scrollread f167a1d](https://github.com/phantom755/scrollread/tree/f167a1db886796084370361e2ea4011c3ff731ba). Use new private output names. Set the example paths to your private copies from the [fit rehydration guide](../scrollread-fit/README.md). The operator utility accepts an independently supplied digest. The study runner itself pins this specific archive. The adapter checks the Git blob before executing just the original Move constructor and forward method.

The digest below is for the original archive. For a fresh fit, obtain `second_sha256` from its `PHerc1447-verified.json` after the verifier has succeeded with your saved lock digest. Use that archive digest for the point check.

~~~powershell
$env:FIT_SHA256 = '95eef2b99cbf06bb78a65985ac6180453793986b0f063d659b2995ab760c0d01'
$fit = '../../local-scrollread-1447/work/fit/PHerc1447'
python -B check_points.py --source ../../local-scrollread-1447/upstream --fit "$fit/second.npz" --sha256 $env:FIT_SHA256 --xyz ../../local/points.npy --output ../../local/targets.npz
~~~

A matching Boolean array can be supplied with `--mask`. The script retains the input shape. Inspect `source_valid` first. False indicates a masked, nonfinite or out-of-volume source point and gives a NaN output. For each remaining point `xyz` holds the native C result. If `target_in_bounds` is false, keep the raw result for diagnosis and do not sample it as a valid target. These checks use closed voxel-center bounds. They do not test a whole patch, CT availability at that point, or sheet identity.

Check `outside_lattice`, `any_zero_node` and `only_zero_nodes` independently. A target can be physically inside C while its residual comes from nearest-edge extension or nodes whose displacement was forced to zero. The point evaluator extrapolates the affine part, not a clipped output coordinate. A geometric warning alone never removes a site from the main comparison. See the [native implementation notes](NATIVE.md) and [independent calculation](ORACLE.md).

## Inputs for the study

The defaults assume a trusted checkout of [Remount 1447 at b536af14](https://github.com/NicholasWierenga/vesuvius-remount-1447/tree/b536af14114f92fdd0ae0af59dc9f5d690d797e5) with this directory named `scancheck` and the [earlier direct-refit addendum](../refit/README.md) at `refit`. Separate directories are supported by `--repo` and `--refit-source`. Use the same tested Python environment and software versions as [the direct comparison](../refit/REPLAY.md). No GPU is required for the point evaluator or study.

The examples assume an existing private workspace in `../../local`. The direct subfolder holds the frozen direct scroll-relink comparison fit and its registration read trace. This is different from the new scrollread archive. The data subfolder holds the existing checksummed references and native A and C blocks. Review any pinned upstream modules, including HARMOS, before running. The texture folder is the original texture-study work directory containing `evaluation`, including `centers.npz`, `scores.npz`, `queries` and the local CT cache. Supply `--cache` or `--ink-chunks` for already populated alternative CT roots if necessary. The script only reads the original planned cubes. It stops if those are missing. All outputs must remain private and outside the checkout.

## Commands

From this directory, set SCROLLREAD_GIT to a local Git repository with the pinned move.py revision. HEIGHT_STATS points to the previously verified height estimator. The optional tests requiring actual Move source run when the Git path is set. Tests use synthetic archives and public control aggregates. The six-route control run requires no challenger fit.

~~~powershell
$env:SCROLLREAD_GIT = (Resolve-Path ../../local-scrollread-1447/upstream).Path
$env:HEIGHT_STATS = (Resolve-Path ../refit/height_stats.py).Path
python -B -m pytest -q -p no:cacheprovider .
python -B run_comparison.py --controls-only --data ../../local/data --texture ../../local/texture --refit ../../local/direct --out ../../local/control-check
~~~

### Compare a fresh fit to the original study

Keep `scrollread-fit/` beside `scancheck/`, even with explicit `--repo` or `--refit-source` paths. The comparison uses the adjacent verification script and its original preflight file.

First finish the [separate fit and verification](../scrollread-fit/README.md). That process creates `PHerc1447-touches.csv` and prints a digest for the new lock. Keep the value of `$Seal` printed by the fit. If you changed PowerShell sessions, supply the saved 64-character value again. Return to this directory and use the [comparison environment](../refit/REPLAY.md). Run the control commands above first. Use short, separate paths outside the checkout for the data, the external repository and all outputs.

~~~powershell
$Work = (Resolve-Path ../../local-scrollread-1447/work).Path
python -B run_comparison.py --data ../../local/data --texture ../../local/texture --refit ../../local/direct --source $env:SCROLLREAD_GIT --rebuild-work $Work --lock-sha256 $Seal --out ../../local/replay-check
python -B verify.py ../../local/replay-check --rebuild-work $Work --lock-sha256 $Seal
python -B verify_controls.py ../../local/control-check/blocks ../../local/replay-check/blocks
~~~

The [rebuild checks](rebuild.py) require the same numeric parameters, every logical request including repetitions and all 8,165 storage cubes with their decoded hashes and request counts. The producer audit rechecks the complete execution log first. A fresh run has its own timestamp and file digests. Worker scheduling can change request order and the number of cache decodes. The comparison checks these two details within the new run and allows them to differ between runs. It records the new identity in `api.json`. All result fields use the same reference values and tolerances as before.

The exact comparison stops if any fitted array, interval, request count or decoded CT content differs. A changed fit may still be useful, but requires its own evaluation. A replay of an earlier fit on the same cached data is a reproducibility check, not an independent sample.

### Verify the original run

The following commands apply only to the archived fit and matching logs. They require the original timestamped lock. The new fit above has a different lock, even when the parameters match.

~~~powershell
$fit = '../../local/fit/PHerc1447'
python -B run_comparison.py --data ../../local/data --texture ../../local/texture --refit ../../local/direct --source $env:SCROLLREAD_GIT --fit "$fit/second.npz" --lock "$fit/lock.json" --touches ../../local/PHerc1447-touches.csv --boxes "$fit/boxes.jsonl" --out ../../local/scan-check
python -B verify.py ../../local/scan-check
python -B verify_controls.py ../../local/control-check/blocks ../../local/scan-check/blocks
~~~

Each auxiliary input is optional for exploratory replay, but comparison to the bundled receipt requires the complete matching files. The receipt checks integer counts and identities exactly and floats within 10⁻⁷. The independent evaluator applies the stricter source and direction checks during the run. The analysis marks the new exposure as unknown where it cannot verify complete requests. It never invents the rejected windows from the final retained controls. See [footprint schema](EXPOSURE.md).

## Interpreting a replay

`blocks/support.json` records attempted, shared and scored support. Keep `blocks/comparison.csv` and `blocks/queries.npz` private. The full analysis requires a separate [coordinate cross-check](ORACLE.md) on 390,260 points, with absolute tolerance 10⁻⁵ target voxel, matching physical validity and identical residual-support flags. It halts on disagreement. `paired.json` gives separate height-band interval estimates for the two frozen splits. `texture.json` and `normals.json` capture the high-density and normal-direction endpoints separately. `geometry.json` measures local orientation and spacing. `exposure.json` tracks fit-request overlap. `api.json` and `oracle.json` describe archive identity and independent numerical agreement.

The project [data notice](../DATA.md), [texture sources](../texture-study/NOTICE.md), [registration provenance](../refit/PROVENANCE.md) and [scrollread license](https://github.com/phantom755/scrollread/blob/f167a1db886796084370361e2ea4011c3ff731ba/LICENSE) apply. Code and documentation were prepared by OpenAI Codex and specialist AI agents. No independent human review, reading or adoption is claimed.
