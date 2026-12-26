"""Write a new Markdown point report from the frozen evaluation and reserve tables."""
from pathlib import Path
import argparse
import csv
import json

ROOT = Path(__file__).resolve().parent / "evidence"


def table(name):
    with (ROOT / name).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def f(val, digits=3):
    return f"{float(val):.{digits}f}".replace("-", "−") if val != "" else "—"


def gain(row, digits=3):
    x = f(row["paired_gain"], digits)
    if row["gain_lo"]:
        return x + " [" + f(row["gain_lo"], digits) + ", " + f(row["gain_hi"], digits) + "]"
    return x


def methods():
    return {"candidate": "Frozen fit", "official": "Official R2", "atlas": "Atlas",
            "public_mean": "R2 / atlas mean", "official_affine": "R2 affine",
            "yuichi_affine": "Yuichi affine", "hagh_affine": "Hagh affine"}


def report():
    stats = {(r["split"], r["population"], r["endpoint"], r["method"]): r for r in table("results.csv")}
    coverage = json.loads((ROOT / "coverage.json").read_bytes())
    labels = {"eval": "Evaluation", "reserve": "Reserve"}
    out = []

    def add(s=""):
        out.append(s)

    def row(*cells):
        add("| " + " | ".join(map(str, cells)) + " |")

    def head(*cols):
        add()
        row(*cols)
        row("---", *(["---:"] * (len(cols) - 1)))

    add("# PHerc. 841 · local agreement across two acquisitions")
    add()
    add("**Local point agreement improved, while the surface test failed.** "
        "At the 93 eligible locations among 97 tested, the mean texture score across three grids was 0.64868 for the fit, "
        "0.66084 for official R2 and 0.65658 for the atlas. The fit lost 61 of 93 comparisons to R2. "
        "See the [separate surface evidence](../surfaces/evidence/summary.csv). "
        "The point results below do not establish a benefit for mesh transfer.")
    add()
    for key, name in (("official", "official R2"), ("atlas", "the public atlas")):
        met = [label.lower() for split, label in labels.items() if coverage[split]["directional_checks"][key]]
        statement = ("on both splits" if len(met) == 2 else "on " + met[0] + " only" if met else "on neither split")
        add(f"The frozen fit met the directional criterion against {name} **{statement}**.")
    add()
    add("The criterion requires a lower median, lower 90th percentile and a positive median within-site reduction on the same accepted matches. "
        "The primary comparator was the full official nonlinear map. This is a new fit on PHerc. 841. "
        "The earlier PHerc. 1447 study supplied the local reference procedure. No PHerc. 1447 coefficients were used.")
    add()
    add("## Point discrepancies")
    add()
    add("D is the 9.366 µm survey. F0 is the 2.403 µm zoom coordinate frame. The local reference used the survey and the zoom at level 2 "
        "(9.612 µm). Distance is the Euclidean separation from its automated match in F0 voxels. "
        "The reported gain is the median of baseline distance minus fit distance within each site. "
        "Wins and losses refer to the fit. Brackets span the central 95% of 10,000 bootstrap draws of 12 whole height bands. "
        "These intervals describe variation within one specimen. The maximum column includes the zero-based site index.")
    for split, label in labels.items():
        c = coverage[split]
        counts = c["reasons"]["status"]
        add()
        add("### " + label)
        add()
        reasons = {"empty_block": "an empty block", "boundary_peak": "a boundary peak",
                   "insufficient_texture": "insufficient texture", "weak_peak": "a weak peak",
                   "ambiguous": "an ambiguous peak", "local_disagreement": "local disagreement"}
        excluded = [f"{n} for {reasons[k]}" for k, n in counts.items() if k != "ok"]
        add(f"The reference accepted **{counts['ok']} of {c['attempted']}**. It rejected " +
            ", ".join(excluded[:-1]) + " and " + excluded[-1] + ".")
        head("Map", "Median", "P90", "Maximum (site)", ">1 / >2 / >4", "Paired gain [interval]", "Wins / ties / losses")
        for k, name in methods().items():
            r = stats[split, "primary", "distance", k]
            paired = " / ".join([r["candidate_wins"], r["ties"], r["candidate_losses"]]) if k != "candidate" else "—"
            row(name, f(r["median"]), f(r["p90"]), f(r["maximum"]) + " (" + r["worst_site"] + ")",
                " / ".join(r[k] for k in ("gt1", "gt2", "gt4")), gain(r), paired)
        add()
        new = stats[split, "primary", "distance", "candidate"]
        add(f"The fit's median and P90 correspond to {f(new['median_um'])} and {f(new['p90_um'])} µm.")
    add()
    add("### Where the fit missed")
    add()
    add("The atlas had a smaller maximum on evaluation. The two largest fit discrepancies in each split are shown below. "
        "Reserve site 35 passed both local checks and still favored both published maps. "
        "Neither check guarantees the fit will land on the right layer.")
    head("Split", "Site", "Height band", "R2", "Atlas", "Fit", "Local confirmation", "Complete grid")
    for split, label in labels.items():
        accepted = [r for r in table(split + "_scores.csv") if r["status"] == "ok"]
        for item in sorted(accepted, key=lambda r: -float(r["candidate_F0"]))[:2]:
            row(label, item["site"], item["band"], *(f(item[k+"_F0"]) for k in ("official","atlas","candidate")),
                *("Yes" if item[k] == "True" else "No" for k in ("confirmed", "grid_complete")))
    add()
    add("The point-only R2 / atlas mean averages the predicted coordinates before measuring distance. "
        "Its paired interval on reserve spans zero. The smaller median and P90 for the fit do not establish "
        "a clear paired advantage over that inexpensive average throughout the specimen.")
    add()
    add("## Fixed-grid agreement")
    add()
    add("These are medians of raw Pearson correlations on common grid positions. Eligibility is independent of FFT acceptance. "
        "Counts of shared and positive source samples include every attempt before the contrast and size checks. "
        "Positive paired change favors the frozen fit. See [all controls and subsets](evidence/results.csv).")
    head("Split", "Eligible / attempts", "Shared / source samples", "Official R2", "Atlas", "Fit", "Gain vs R2 [interval]", "Gain vs atlas [interval]")
    for split, label in labels.items():
        c = coverage[split]
        off, atlas, new = (stats[split, "primary", "grid", key] for key in ("official", "atlas", "candidate"))
        row(label, f"{new['n']} / {c['attempted']}", f"{c['common_grid_samples']:,} / {c['source_grid_samples']:,}",
            *(f(r["median"], 4) for r in (off, atlas, new)), gain(off, 4), gain(atlas, 4))
    add()
    add("The grid had too few samples on 39 evaluation and 22 reserve attempts. Low contrast removed another 3 and 6. "
        "The primary grid allows zeros in the zoom and drops zero source samples. A shared mask edge can inflate raw correlation.")
    add()
    add("## Sensitivity to masks and earlier calibration")
    add()
    add("**No accepted pair passed the whole-block check.** Both full 64³ arrays had to be positive everywhere and have sufficient contrast. "
        "The data cannot resolve how the FFT reference would behave with this strict support requirement. "
        "A zero may mark a mask or an isolated low-intensity sample. Each row uses the same points across all listed methods. "
        "Local confirmation requires positive interpolation taps with adequate contrast, a raw correlation of at least 0.60 and no larger correlation after six one-voxel perturbations. "
        "The complete grid checks every positive-weight corner for all maps on all 729 grid positions. Small subsets are highly unstable.")
    head("Split and subset", "Sites", "R2 median", "Atlas median", "Fit median", "Fit P90", "Gain vs R2 [interval]", "Gain vs atlas [interval]")
    for split, label in labels.items():
        for group, name in (("common_primary", "eligible on both endpoints"),
                            ("full_support", "whole blocks positive"), ("common_full_support", "whole blocks and grid"),
                            ("confirmed_reference", "locally confirmed"),
                            ("confirmed_and_complete_grid", "confirmed and complete grid"), ("atlas_clearance", "clear of atlas controls")):
            off, atlas, new = (stats[split, group, "distance", k] for k in ("official", "atlas", "candidate"))
            row(label + " · " + name, new["n"], *(f(r["median"]) for r in (off, atlas, new)), f(new["p90"]),
                gain(off), gain(atlas))
    add()
    add("The reserve interval against R2 spans zero after local confirmation, both with and without the complete-grid requirement. "
        "The evaluation interval against the atlas spans zero when sites close to its controls are excluded. "
        "The atlas exclusion requires both block centers to be more than 160 working-grid voxels from its published landmarks and review sites in maximum coordinate distance. "
        "This cannot rule out all prior use of nearby material.")
    add()
    add("### Grid sensitivities")
    add()
    add("A complete grid requires positive support at every contributing interpolation corner for every map, "
        "on all 729 samples, with standard deviation at least 3 for all signals. It can pass when an unrelated block voxel is zero. "
        "The point-only mean is excluded from grid tests by design.")
    head("Split and subset", "Sites", "R2 median r", "Atlas median r", "Fit median r",
         "Gain vs R2 [interval]", "Gain vs atlas [interval]")
    for split, label in labels.items():
        for group, name in (("common_primary", "eligible on both endpoints"),
                            ("full_support", "complete grid"),
                            ("confirmed_and_complete_grid", "confirmed and complete grid"),
                            ("atlas_clearance", "clear of atlas controls")):
            off, atlas, new = (stats[split, group, "grid", k] for k in ("official", "atlas", "candidate"))
            row(label + " · " + name, new["n"], *(f(r["median"], 5) for r in (off, atlas, new)),
                gain(off, 5), gain(atlas, 5))
    add()
    add("Among the 50 locally confirmed evaluation matches with complete grids, the atlas has a higher median r. "
        "The fit wins 32 of the 50 paired comparisons. A median of within-site gains can differ in sign from a difference of medians. "
        "These checks reuse the original blocks and do not remove mask effects from the original FFT search.")
    add()
    add("## Public diagnostic")
    add()
    external = {r["method"]: r for r in table("public43.csv")}
    new = external["candidate"]
    add(f"Of the 43 previously published units marked lines-up, {new['near_any_train_block']} lie within 160 working-grid voxels of a training block center in at least one frame. "
        "Public locations and outcomes were known before this study. Use these numbers only to check compatibility with published scoring.")
    head("Map", "Median", "P90", "Maximum", "Worst ID", "Above 4")
    for k in methods():
        data = external[k]
        row(methods()[k], f(data["median"]), f(data["p90"]), f(data["maximum"]),data["worst_unit"], data["gt4"])
    add()
    add("The atlas retains the lowest public P90. Height-band variation, interpolation noise, boundaries, the coarser zoom working grid and neighboring layers all limit interpretation. "
        "These are automatic local correspondences on one specimen. They cannot verify a particular sheet, ink or text.")
    add()
    add("Derived from the CT data of Giorgio Angelotti et al., Vesuvius Challenge (2026), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). "
        "See [credits and changes](SOURCES.md), [the plan](PLAN.md) and [access checks](GOVERNANCE.md).")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    if not (ROOT / "checksums.json").is_file():
        raise ValueError("Both blind runs must be closed before reporting")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    target = cli.parse_args().out
    with target.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(report())
