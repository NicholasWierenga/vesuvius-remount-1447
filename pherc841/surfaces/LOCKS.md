# Surface study provenance and replay checks

This module records a separate use test on PHerc. 841. All times below are UTC on 26 December 2026. The plans were frozen locally. The hashes identify bytes or an explicitly normalized representation. They are reproducibility checks and carry no external time attestation.

## Sequence

- The survey and fine acquisitions, published grid provenance, their exact coordinate agreement and the field limits were known before selecting sites. [Plan](PLAN.md) and [profile rules](profiles/PLAN.md) were set before reading native CT for this panel. [The additional positive-tap analysis](SUPPORT.md) was fixed before CT access after a synthetic shared-boundary failure had been reported.
- At 01:11 the draw was sealed at 97 sites in 33 survey cubes. Two rays or grids can share a cube. All 194 distinct native blocks were assigned the surface role. No site was replaced after acquisition. Each row of [the block ledger](evidence/blocks.csv) identifies one decoded uint8 volume by SHA-256 in native ZYX order. The source block addresses are recovered from the geometry draw.
- Public control scores were computed before the fitted predictor was supplied. The frozen candidate was released for scoring after the independent model lock at 01:25:48. The 97-site rerun retained the entire control record. The trial scores and intervals were sealed by 01:29. Neither the choice of model, locations nor comparison rule was changed after looking at those outcomes.
- The [dual-map exclusion](provenance/README.md), public-map midpoint lag discrepancy, [cube influence diagnostic](stability/README.md) and taper description are supplementary. The midpoint projects the arithmetic mean of the two full nonlinear coordinates. There is no midpoint fit, new search or alternative primary analysis.
- The numerical audit file retains cube membership, named eligibility flags, per-site measures, refusal reasons and scope indicators. It omits the original vertex coordinates and image arrays. The offline audit uses a representative position within each cube only to reconstruct joint 256 and 512 cube memberships. Binary exclusion flags encode the original strict greater-than-160 comparisons. The native replay computes these from the original points. Image interpretation and an external anatomy check remain separate questions.

## Input identities

| Item | SHA-256 |
|---|---|
| Shared allocation plan | `c56861f7d5cbd47ee98fb0c4be5c4ede2a27725cec2d2148b3349c64fcea5227` |
| Surface plan | `2ed6fbd2559d5b43db5978271e38921efa0a0e33f5dcd3752585dd6cad8209df` |
| Positive support control | `db66d898e25d10b99b90af232257e8151d68677f6e6cd6d31adbf5584791e84c` |
| Normal-ray plan, LF | `ce439fed0740e557e97ef2a8b62e30b915ba36218874f896fd86a7fbcfde5693` |
| Competing-crest plan, LF | `aa9c14c20cdb3a8b0a8686a4438921717c80efff3af2308b039c4a0cbfd94a5f` |
| Public mesh manifest, LF | `152e52f3ed89707174f27bcdcf509f9a38556b08684725467f936f36fff986a4` |
| Original geometry receipt | `ae4269fe010f0d2f9f288e45e2659170005dab652ee3db5b6c8b5a5e782099aa` |
| Portable ordered site identities | `4100f4eb4db7c8b7d5f64d8042ff807d9258fefe052269b1c255629a1f50e0fc` |
| Original decoded block receipt | `e8d3e63aabe825d49b606823aca90adeb67358cfd8bb613d5ed199aa32efc471` |
| Official R2 record | `61f199e32bb71b71d916aeb11e4281e347e9ea2a96e29bf8d89dd97ed0f1a323` |
| Atlas record | `eddfc555c4e82721d8a82dcf7bf5595dfa245cb76a252c99d3f03d984d58b27b` |
| Original fitted model lock | `fa7045475097329b1b2b4a10f81f0948be517d5f863bf6fa86bd7b61b0f3d357` |
| Original parameter file | `be2e0412418462a0afc32d89ccec23d8dd115a5f0fe1d10344e8b32ce252ef5e` |
| Original controls before candidate | `3d9183258f55ca0e2bd502a5406cc5d0acf60339ac3794519a5f4e74cedeaccf` |
| Original complete candidate rows | `6b5c1d019399ad5d05a425090b882c60a26deb29b56dbc5a8d67b2597b5a115c` |
| Original complete summary | `30d32682fc93453ca1c7195e54ae033a12619fc56a5422e50921522af500b6f5` |
| Distributed score records, LF | `49d3a9ad98dfcbd07a7acd20a543ef5290b47ffb8f5e4b4a54612cf0ca863f1d` |

The portable site identity is SHA-256 on compact JSON of the ordered lists `[id, segment, row, column, D_block_XYZ, F_block_XYZ]`. Historical model and full record hashes above identify the original internal study. The portable packaging splits out coefficient arrays, uses a public geometry reader and deliberately changes the parameter manifest representation. A replay should match the measurements and decisions. Its file hashes need not match the original internal working JSON.

## Checked assembly

Rehearsed with the packaged release predictor, `assessment/pair841.py` and `assessment/controls841.py` from the combined checkout. The public parameter manifest SHA-256 during that rehearsal was `80fdf9729ec20fef60b20cc2bb4c89374d1192d1a217e29b175967f1d8492879`. The model loader checked its own coefficient hashes. With all inputs available locally and network access disabled in the reader, all 97 native records reproduced the distributed measurements within 1e−7 and the summary CSV matched byte for byte. Local rerendering reproduced the three PNGs exactly. Plot pixels can vary on other systems. The offline audit needs neither the predictor nor the shared reader.

Checks on the original panel also independently recomputed explicit interpolation weights and correlations on sample sites. An implementation using all eight corners verified the zero-weight edge cases. A separate arithmetic check verified all five control transforms on synthetic points. These software tests cannot determine actual winding identity.
