# Where the correction is active

This descriptive check uses only published coordinates, frozen mappings and eligibility flags from the surface replay. No image intensities enter the calculation. [Aggregate measurements](diagnostics.json) · [Source credits and licenses](SOURCES.md)

**There was no unsupported subgroup.** All 108,731 survey vertices received positive correction weight. Among 97 selected centers, 96 were at full weight to numerical precision. The remaining center had weight 0.99999920. A comparison of well-supported and poorly supported sites therefore cannot explain the surface results. No cutoff or model parameter was changed.

| Vertex population | Count | Full weight | Partial | Minimum weight | Median movement, µm | P90 movement, µm |
|---|---:|---:|---:|---:|---:|---:|
| Survey mesh vertices | 108,731 | 107,259 | 1,472 | 0.98157970 | 2.150 | 4.565 |
| Center in bounds in D0, F0 and F2 | 107,619 | 107,040 | 579 | 0.99975427 | 2.133 | 4.587 |
| Selected sites | 97 | 96 | 1 | 0.99999920 | 1.904 | 4.030 |
| Common eligible sites | 93 | 92 | 1 | 0.99999920 | 1.904 | 3.945 |

The unit is one present survey mesh vertex. Adjacent vertices and separate surfaces may share tissue. The first row includes 1,112 vertices without joint center support. The two site rows use only the center of each patch. Eligibility requires a usable texture measurement for the official mapping, atlas and fitted model at the same site.

## Weight and movement

The frozen predictor evaluates `model.support(x)` at a survey level-zero XYZ point. Its weight multiplies a capped correction in survey coordinates before applying the full official registration. The support field uses a cubic B-spline interpolation of a lattice defined by distances to the third nearest of 1,513 distinct training locations. At each knot the weight falls smoothly to zero by a distance of `1280 − 2√3 × (1280/12)` survey voxels. The smaller knot radius allows for interpolation. Nonzero weight at a query requires at least three training locations within 1,280 survey voxels in Euclidean distance. Full weight here means within 10⁻¹² of one to allow floating-point roundoff. Zero weight would leave the official mapping unchanged.

Support can stay high outside the fine image. It does not test tissue occupancy, known labels, unique correspondence, residual accuracy or the full sampling window. Independently check valid coordinates, interpolation support and signal quality. A predictor with finite output can still select the wrong layer.

Movement is the Euclidean distance between the fitted and official **fine level-zero XYZ outputs** at each survey vertex, times 2.403 µm per fine voxel. It includes the effect of the nonlinear mapping. It measures change from the incumbent, not registration error or the size of the internal survey correction.

## Proximity to public fit points

This separate **post-hoc sensitivity** uses the 330 official and 297 atlas landmark pairs. A center is near a fit if its D0 survey location or its published transferred F2 location lies within 160 voxels in maximum norm of a corresponding-frame fit point. Equality counts as near. Convert F0 to F2 as `(F0 + 0.5)/4 − 0.5`. The distance is a numerical convention in each grid, equivalent to half-widths of 1.499 mm in D0 and 1.538 mm in F2.

| Population | Near official | Near atlas | Near both | Near either | Outside both |
|---|---:|---:|---:|---:|---:|
| 107,619 in-bounds centers | 16,138 | 24,383 | 3,911 | 36,610 | 71,009 |
| 97 selected | 22 | 19 | 5 | 36 | 61 |
| 93 common eligible | 20 | 17 | 4 | 33 | 60 |

Excluding both neighborhoods leaves 61 selected centers, of which 60 are commonly eligible. This is a descriptive subset only. Both registrations can be influenced by more distant points. Proximity alone establishes neither direct reuse nor independence.

## Reproduction

From `pherc841/`, use the same verified model, assessment records and mesh cache as the surface replay. Replace `REPLAY` with the local directory produced by the full replay. The geometry-only draw lacks the eligibility records.

```sh
python -m pytest -q surfaces/provenance
python -m surfaces.provenance.taper --sites REPLAY/sites.json --rows REPLAY/rows.json
```

From inside `surfaces/`, use `python -m provenance.taper` with the same inputs. The defaults are the `pherc841/` directory’s `model841.py`, `model.json` and `assessment/`. Override them with `--model-dir`, `--parameters` or `--assessment`. Set `PHERC841_MESH_CACHE`, supply `--meshes` or use `PHERC841_CACHE/meshes`. Output goes to stdout or a new `--out` JSON file. Source records and local per-site logs are not included here.
