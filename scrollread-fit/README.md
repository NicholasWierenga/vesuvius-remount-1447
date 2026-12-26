# Reproduce the optional PHerc.1447 ScrollRead comparison

The named `second` fit in [ScrollRead 0.1.0](https://github.com/phantom755/scrollread/tree/f167a1db886796084370361e2ea4011c3ff731ba) maps native survey **A0** (`20250521151220`, 8.640 µm) to native acquisition **C0** (`20261223111419`, 8.139 µm). The driver calls the original `move.fit` CPU routine with the named CLI defaults. It records the input ranges and writes a local Move archive. Existing parameters can be checked separately, without PyTorch or a scan download.

No scans, fitted displacements, registration archives, transformed points, test references or scores are bundled here. The neighboring `scancheck/` study owns the independent comparison. Keep all generated data private. Read the [PHerc.1447 record](https://scrollprize.org/data_browser/PHerc1447), [dataset citation instructions](https://scrollprize.org/data#how-to-cite) and [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/) before downloading data. The external [MIT source](https://github.com/phantom755/scrollread/blob/f167a1db886796084370361e2ea4011c3ff731ba/LICENSE) remains in its own checkout.

## Rebuild from an empty working directory

The tested setup uses Windows PowerShell, CPython 3.12.16 x64 and Git. Run these commands **inside this packet's `scrollread-fit/` directory**, using a new sibling directory for all retrieved files and outputs. Use a trusted Python installation and Git executable. The explicit Git commands obtain the exact external commit. No setup script from that repository is run. Leave it clean, outside the work area and off the Python path. If you already have a clean, ordinary checkout at that exact commit, assign its absolute path to `$Checkout` and skip the three Git commands.

```powershell
$ErrorActionPreference = 'Stop'
$Base = (New-Item -ItemType Directory -Path ../../local-scrollread-1447).FullName
$Work = Join-Path $Base work
$Checkout = Join-Path $Base upstream
$Pin = 'f167a1db886796084370361e2ea4011c3ff731ba'
git init $Checkout
git -C $Checkout fetch --depth 1 https://github.com/phantom755/scrollread.git $Pin
git -C $Checkout -c core.autocrlf=false checkout --detach FETCH_HEAD
if ((git -C $Checkout rev-parse HEAD) -ne $Pin) { throw 'Wrong checkout' }
py -3.12 -m venv (Join-Path $Base env)
$Python = Join-Path $Base 'env/Scripts/python.exe'
function Invoke-ScrollReadCheck {
    & $Python -I -B @args
    if ($LASTEXITCODE -ne 0) { throw 'Command failed. Review the first error.' }
}
Invoke-ScrollReadCheck -m pip install --only-binary=:all: -r requirements.txt
Invoke-ScrollReadCheck prepare.py --work $Work --fetch
Invoke-ScrollReadCheck fetch.py --work $Work --fetch
Invoke-ScrollReadCheck fit.py --work $Work --checkout $Checkout
Invoke-ScrollReadCheck fit.py --work $Work --checkout $Checkout --fit | Tee-Object -Variable Transcript
if ($Transcript[-1] -notmatch '^SEALED PHerc1447 ([0-9a-f]{64})$') { throw 'Missing final seal' }
$Seal = $Matches[1]
Set-Content -LiteralPath (Join-Path $Base 'seal.txt') -Value $Seal
```

The first `fit.py` invocation checks the mirror, environment and source. The second runs the fit once. Its final `SEALED` line supplies the SHA-256 of the complete local lock. Save the digest separately. A failure without a sealed directory is not a fitted result. The driver refuses to replace a previous fit. Use a clean, separate work area to investigate a failed run.

```powershell
Invoke-ScrollReadCheck verify.py --work $Work --lock-sha256 $Seal
$Fit = Join-Path $Work 'fit/PHerc1447'
$Parameters = Join-Path $Fit second.npz
$Lock = Join-Path $Fit lock.json
```

The input check verifies the source revision, tree, index, working-tree contents and selected source digests before loading only the checked modules. See [loader assumptions](TRUSTED.md). The CPU runtime, installed packages and source identity are separate checks. The tested PyPI wheel reports PyTorch `2.16.0+cpu`. A CUDA build is rejected. Numerical and thread settings are in [the preflight](preflight.json). Bitwise results across systems are not assumed.

## Network and storage

The preparation step retrieves 18 small metadata records and six level listings. The mirror fetches **855 public packed objects totaling 1,141,190,001 bytes**, plus metadata, using at most three concurrent HTTP requests. The transport reserves at most 6,000,000,000 bytes including allowances and retries. Do not run parallel downloads into the same work area. Allow several GB beyond the environment for input, logs and temporary files. Native fitting runs offline and may take several minutes. The original thread pools handle local file access and patch assembly. CPU affinity is restricted to three logical processors and numerical kernels use one thread.

For a prior complete recording, replace `--fetch` in **both** commands with `--from-cache PATH_TO_PRIOR_WORK`. Verified local objects may be hardlinked. Keep both copies immutable. Omit both flags to audit an existing mirror. Hashes bind the metadata, listings, ETags, payloads and indexed layout. If a source changes, the checks stop. Official sparse fill counts only when supported by the complete listing or a valid empty index entry. A missing listed object fails verification.

## Local outputs and a supplied fit

- `fit/PHerc1447/second.npz` is the upstream Move. `input.json`, `receipt.json`, `stages.jsonl` and `lock.json` record settings, outcome and digests.
- `boxes.jsonl`, `cubes.jsonl` and `io.jsonl` record requested regions, cache accesses and local file reads. These logs use ZYX. An audit checks coverage, repeat identity, sparse fills, file intervals and the content ledger.
- The verification command creates `PHerc1447-touches.csv` and `PHerc1447-verified.json` in the work area. The CSV uses **XYZ** native level-zero, half-open bounds. Each row is one distinct requested cube at a stored level. Prefetch includes objects that fitting never decodes. Reading a coarse block also exposes the physical region it represents. Withheld point labels alone do not imply independent image data.

For the sibling study, supply the generated `$Parameters` and `$Work/PHerc1447-touches.csv` to its replay workflow. [The local reader](READ_FIT.md) also accepts a previously supplied NPZ by its trusted SHA-256. Never guess the acquisition pair from an archive alone. For a separate check on your own local corresponding points, prepare a UTF-8 CSV headed `id,ax,ay,az,cx,cy,cz`. Values are native, unrounded XYZ voxel centers. The following command needs only NumPy and SciPy and reads no CT.

```powershell
$Pairs = Join-Path $Base paired-points.csv
Invoke-ScrollReadCheck score_points.py --lock $Lock --sha256 $Seal --points $Pairs --out (Join-Path $Base local-scores.json)
```

For an already rehydrated archive replace `--lock $Lock --sha256 $Seal` with `--parameters PATH_TO_NPZ --sha256 TRUSTED_NPZ_SHA256`. This optional point check reports Euclidean distances in C0 voxels and µm. Every input row, including duplicates, contributes once. Invalid rows fail the command. It cannot reproduce a different point selection, surface metric or image-based endpoint without that study's inputs. The inverse is an iterative numerical solve. Check its residual and preserve failures.

## Verification scope

The [method note](METHOD.md) describes coarse selection, refinement and uncertainty. The fit uses a fixed seed. Its native peak criterion is not an accuracy score. The released tools were checked on cached input, sealed observations and synthetic coordinates. The separated packaging is a replay interface, not an additional independent fit. Run `python -B -m pytest -q` here in the pinned environment. Set `SCROLLREAD_CHECKOUT` to the clean checkout and `PHERC1447_RECORDINGS` to the working directory to include the optional local checks. Codex AI agents prepared the wrapper, tests, readout and notes. No external endorsement is implied.
