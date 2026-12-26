# Surface texture and nearby ridges on PHerc. 841

**Keep the official revision 2 (R2) coordinate convention for this panel.** The frozen candidate scored lower on local bandpass texture than both full nonlinear controls. It retained all 93 usable sites, but failed the prespecified improvement criterion. The comparison cannot determine which winding a point actually belongs to.

## Which score governs the decision?

The [surface plan](../PLAN.md) fixes the outcome before scanning. At each survey vertex, transfer all 2,601 points of a 9 × 17 × 17 patch in normal, row-tangent and column-tangent order. In each tangent plane apply the separable kernel [1, 2, 1]/4 once and three times with valid support. Subtract the three-pass result from the centered crop of the one-pass result. [The scorer](texture.py) computes one signed correlation across all 9 × 11 × 11 remaining samples, without searching offsets or reversing contrast. This score is called V below. Raw correlation uses the original samples.

Of 97 planned sites, three failed the target contrast threshold and one contained a nonpositive survey sample. The three maps retained exactly the same 93 sites across 33 survey cubes. Each mean gives equal weight to the three grid means. Deltas are the frozen candidate minus the named control. The [numeric records](../evidence/scores.json) and [summary](../evidence/summary.csv) use `official` for R2 and `atlas` for the ericnyt nonlinear map.

| Test | Sites | R2 | Atlas | Frozen candidate | Δ vs R2 | Δ vs atlas |
|---|---:|---:|---:|---:|---:|---:|
| V, primary | 93 | .66084 | .65658 | .64868 | −.01216 | −.00790 |
| V, positive interpolation taps | 69 | .65985 | .65484 | .64660 | −.01325 | −.00824 |
| Raw, same primary support | 93 | .86223 | .86298 | .86368 | +.00145 | +.00070 |
| Raw, positive interpolation taps | 69 | .86625 | .86706 | .86650 | +.00025 | −.00056 |
| V, noncanonical F0/4 | 93 | .59764 | .59314 | .60460 | +.00697 | +.01146 |

The candidate won 32 and lost 61 sites against R2, and won 38 and lost 55 against the atlas. No ties fell within 10⁻¹⁰. The simultaneous 95% bands were [−.02121, −.00311] and [−.01695, +.00115], respectively. The second band includes zero. The rule required both lower limits above zero and no lost sites. It used 10,000 joint resamples of 256³ source cubes, seed 84127, and the 95th percentile of the maximum absolute deviation across the two paired estimates.

Three practical checks explain why a different summary can mislead.

- **Raw contrast.** A small positive raw difference can coexist with worse agreement in tangent-plane detail. Raw correlation keeps broad intensity variation. The primary score removes much of it. The raw result alone cannot establish better local texture transfer.
- **Mask boundaries.** Positive interpolated intensities can include zero-valued neighbors with positive weights. For example, a half-weight mix of 100 and 0 yields 50. A common transition from 50 to 100 on two otherwise uniform patches gives perfect bandpass correlation in the [synthetic test](test_checks.py). The [strict check](../SUPPORT.md) requires every contributing voxel to be positive in both volumes for every included map, ignoring exactly zero weights. It removes 24 more sites without reversing the primary ordering. Differences between the 93- and 69-site means also reflect which sites remain.
- **Voxel origins.** The prescribed fine level-two coordinate is `F2 = (F0 + 0.5)/4 − 0.5` for full-resolution voxel centers. Using `F0/4` shifts every coordinate by +0.375 F2 voxel per axis. The last row deliberately applies that error to all three maps on exactly the same 93 sites. All three scores fall, yet the relative ordering reverses. This illustrates sensitivity to a shared sampling offset. It provides no reason to change the origin or select a map by rerunning the comparison at a different offset.

## Does one source cube drive the result?

As an additional post hoc diagnostic, [leverage.py](leverage.py) omits each occupied 256³ survey cube once. All sites in that cube leave together across all grids. The remaining sites keep their original eligibility. The script recomputes each within-grid mean and gives the three means equal weight. All 33 omissions retained every grid.

| Contrast | Full V difference | Range across 33 omissions | Largest absolute change |
|---|---:|---:|---:|
| Candidate minus R2 | −.01216 | −.01316 to −.01025 | .00191 |
| Candidate minus atlas | −.00790 | −.00948 to −.00581 | .00209 |

No single omission reversed either sign. These ranges measure influence and do not give confidence limits. The 33 estimates share most observations. Nearby cubes can remain correlated. Results apply to these selected survey vertices, the available surface-role blocks and the specified interpolation support. The three grids come from one specimen. The paired fine meshes themselves derive from R2, so agreement with those coordinates checks reproduction only.

Run the commands below from `pherc841/surfaces/` using the supplied records. The first command also accepts a full generated `../../../pherc841-work/surface-run/rows.json` containing the frozen candidate.

~~~sh
python -m stability.leverage evidence/scores.json
python -m stability.leverage evidence/scores.json --strict
python -m stability.leverage evidence/scores.json --raw
python -m pytest -q stability
~~~

The script reads only the provided JSON and prints aggregates. It reports incomplete omissions separately if removing a cube empties a grid. The optional raw comparison holds texture eligibility fixed. Strict mode requires the scorer's joint positive-tap flag on each map. The script cannot reconstruct missing interpolation weights from sampled values.

## What the ridge warning can tell you

The [frozen ridge plan](PLAN.md) and [implementation](check.py) compare projected movement against the distance from an R2-associated bright crest to a neighboring observed crest. A switch requires at least seven of nine rays to favor a competitor on the same side by at least one F2 voxel and fall within two F2 voxels of it. The reference rays remain fixed for all maps.

**Only 5 of 97 sites supported this warning.** There were 78 weak source profiles, seven weak target profiles, six without a coherent rival and one with inconsistent anchors. Support was 2/34, 0/35 and 3/28 in grid order. All five were classified stable for each map. None had at least seven rays with coherent rivals on both sides. The remaining 92 sites are unassessed for switching. Five one-sided checks cannot establish a low jump rate.

A periodic stack shifted exactly one pitch can appear stable, as the synthetic test demonstrates. A target ridge could also represent a different face of the same sheet. Inspect the surrounding structure when identity matters. Do not use this warning to infer anatomical truth, ink visibility or a correction to the registration.

