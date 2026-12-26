# Synthetic checks for misleading profile matches

**A shared mask boundary can look like excellent alignment.** With constant tissue and no internal texture, the zero-backed edge and slab both passed the original static and lag checks. Requiring all contributing trilinear taps to be positive rejected both. The same boundary above a positive background and an identical distant layer still passed. These synthetic failures illustrate why the score alone cannot identify a physical layer.

Run `python -m profiles.adhoc_positive_qa` from the surface benchmark root. The script generates seven deterministic pairs in memory, checks the expected outcomes and prints CSV. It uses the unchanged profile_check.py and positive.py. No scan, model or input files are needed.

| Generated case | Static signed NCC | Original lag check | Failed positions D / F center / F search | Strict lag check |
|---|---:|---|---:|---|
| Shared edge, zero background | .999981 | Pass, zero lag | 153 / 162 / 7,569 | Reject support |
| Six-plane slab, zero background | .998287 | Pass, zero lag | 198 / 198 / 11,574 | Reject support |
| Uniform positive | Undefined | Low contrast | 0 / 0 / 0 | Low contrast |
| All zero | Undefined | Low contrast | 297 / 297 / 14,553 | Reject support |
| Shared edge, background 8 | .999981 | Pass, zero lag | 0 / 0 / 0 | Pass, zero lag |
| Identical layer 8 F2 voxels away | .999688 | Ambiguous | 0 / 0 / 0 | Ambiguous |
| Identical layer 20 F2 voxels away | .999893 | Pass, zero lag | 0 / 0 / 0 | Pass, zero lag |

These synthetic volumes isolate the effect of a shared mask. Parallel 64³ uint8 grids share a center at 31.5 on each axis, with D and F2 pitches of 9.366 and 9.612 micrometers respectively. Constant tissue is 120 in D and 155 in F. The edge begins at plane 32. The slab occupies planes 29 through 34 inclusive. The original score accepted both with nine agreeing rays and peak leads of .2980 and .7844. The support columns count positions touching a nonpositive tap, out of 297, 297 and 14,553 positions respectively. The strict static endpoint requires the first two columns to be zero as well as adequate contrast. The stricter lag check requires all three plus the original lag criteria. Zero lag is rounded to numerical precision.

For the layer controls, positive Gaussian ridges repeat every 8 or 20 F2 voxels. Moving the designated target by one whole period leaves the sampled intensities identical. Within the ±12 F2 search, the 8-voxel copy ties the central peak. The 20-voxel copy lies outside the search, leaving an apparently decisive central match despite the designated 192.24 micrometer displacement. **A strong local score cannot establish sheet identity.**

## Signed correlation and missing support

Run `python -m profiles.synthetic` from the surface benchmark root. A common positive gain with constant offsets on individual rays gave signed NCC +1 at the supplied position. Inverting contrast gave −1 and the lag check refused it. The shift direction never reverses CT polarity. Removing one sample outside the central bundle left its fixed correlation measurable but prevented localization. Removing a central sample made both unavailable. Three discordant rays also prevented localization.

In the generated oblique volumes, all 18 shifts spanning −1.75 to +1.75 F2 voxels passed. The largest absolute errors were .0050 F2 at gain 1.13 and noise SD 1, and .0335 F2 at gain .55 and noise SD 4. The cases reuse a synthetic structure and deterministic noise. All six isolated shifts with magnitudes from 3.5 to 12 F2 were refused. The repeating-layer example above shows why a small returned lag can still be misleading.
