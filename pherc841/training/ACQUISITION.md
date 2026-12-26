# Training and development acquisition

This optional step reproduces the block selection used for the PHerc.841 fit. It does not change the supplied predictor. The script checks each requested pair against the complete eligible population and each frame against its assigned role. It then delegates reads to the shared assessment helper and the original acquisition driver.

## Layout and prerequisites

Run from `pherc841/`. These examples use a private directory beside the repository. Use the pinned environment for this release. The acquisition path uses CPython 3.12, NumPy, SciPy, requests, urllib3, google-crc32c and vc-delta3d 0.3.2. Pytest is needed for the small synthetic test. The launcher places training/, assessment/ and the package root first on the module path, in that order. The local training/model841.py serializes fitted parameters. The public record and volume reader come from the assessment setup.

- training/run841.py sits beside training/acquire841.py and training/reader/reader841.py.
- assessment/pair841.py, assessment/controls841.py and assessment/prepare841.py supply the shared interfaces.
- assessment/PLAN.md must retain its original bytes. SHA-256 is c56861f7d5cbd47ee98fb0c4be5c4ede2a27725cec2d2148b3349c64fcea5227. Keep this file exempt from Git line-ending conversion.
- PHERC841_CACHE points to a private directory outside the release. Its records/ folder holds the checked public transforms. The training path uses only train/ and dev/ for block data, with D/ and F/ branches. Never package the cache, per-site output or local correspondence logs.

For a new cache, set PHERC841_CACHE and fetch the public registration records once. The following example uses PowerShell.

    $env:PHERC841_CACHE = [IO.Path]::GetFullPath((Join-Path (Get-Location).Path '../../pherc841-work/cache'))
    $env:OMP_NUM_THREADS = "1"
    $env:OPENBLAS_NUM_THREADS = "1"
    $env:MKL_NUM_THREADS = "1"
    python -B assessment/prepare841.py --fetch

For offline replay use an already populated PHERC841_CACHE and omit the preparation command. See the [public PHerc.841 data page](https://scrollprize.org/data_browser/PHerc0841) for source terms. The [official R2 fit transform](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/transforms/20260319124803-to-20250821151531-r2/fit/transform.json) has SHA-256 61f199e32bb71b71d916aeb11e4281e347e9ea2a96e29bf8d89dd97ed0f1a323. The roles, frame conventions and calibration envelope come from the shared protocol. The comparator maps are unnecessary for the selection calculation itself.

## Geometry-only verification

    python -B -m pytest -q -p no:cacheprovider training/test_training841.py
    python -B training/run841.py check

The test uses fabricated inputs and needs no records. The check requires the prepared R2 record. It disables socket connections and rejects any call to the block reader while regenerating the order. For each role it hashes the entire ordered array of D0/F2 XYZ block addresses in C order, little-endian signed 64-bit integers of shape (N, 2, 3). It emits only aggregate counts and hashes.

| Role | Distinct ordered pairs | SHA-256 |
| --- | ---: | --- |
| train | 2,268 | 2dff4a52fc901d730a9d856ce888ce064e0a79356bd80f729979dbf8a4126c58 |
| dev | 306 | a9adbb274b814454d7ff8ba6028077ad686b5a649cfe728b5710abcc1057e08e |

The complete eligible ordering differs from the subset actually acquired. A matching hash verifies the coordinate population and its order. It does not verify the CT payloads, correspondence estimates or fitted coefficients.

## Private block replay

Choose a fresh output directory for every command. The ranges are zero-based and half-open. The first command below is a small offline replay. It requires the corresponding blocks to be cached. To permit network requests for public data on cache misses, append --fetch to the acquisition command. Only the launcher applies its offline socket guard. Running acquire841.py directly uses the assessment helper's normal cache-miss behavior.

    python -B training/run841.py acquire train 0 1 ../../pherc841-work/private-replay/smoke --workers 1

The recorded batches for the original training run and first two development batches are reproduced by these commands when their CT records are available.

    python -B training/run841.py acquire train 0 96 ../../pherc841-work/private-replay/train1
    python -B training/run841.py acquire train 96 576 ../../pherc841-work/private-replay/train2
    python -B training/run841.py acquire train 576 1200 ../../pherc841-work/private-replay/train3
    python -B training/run841.py acquire train 1200 1700 ../../pherc841-work/private-replay/train4
    python -B training/run841.py acquire train 1700 2268 ../../pherc841-work/private-replay/train5
    python -B training/run841.py acquire dev 0 72 ../../pherc841-work/private-replay/dev1
    python -B training/run841.py acquire dev 72 192 ../../pherc841-work/private-replay/dev2

The original driver journals each attempt and terminal event in blocks.jsonl. It requests the paired F2 block only when the D0 block passes its support threshold. Empty decoded blocks can also represent the source's sparse fill. Keep the acquisition selection, all successful and failed events, and outcomes together. A failed invocation can leave a partial journal. Preserve that directory and choose a fresh destination when retrying. Never replace a rejected ID with a new sample.
