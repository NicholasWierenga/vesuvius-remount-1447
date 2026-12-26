"""Paired cluster summaries of fixed common-support PHerc. 841 surface rows.

The sampling unit is an occupied D0 spatial cube shared across all meshes and
methods. These are descriptive intervals for one acquisition pair.
"""
import numpy as np


def _weighted_median(values, cube, weights):
    """Exact medians of integer-expanded samples without expanding the rows.

    Group adjacent sorted values into bins, locate the middle bin(s), then
    resolve individual ranks inside the selected bin(s). No quantile binning
    approximation is made. The same cube multiplicities apply to every row.
    """
    order = np.argsort(values, kind="stable")
    values, cube = values[order], cube[order]
    n, width = len(values), weights.shape[1]
    step = max(8, int(np.sqrt(n)))
    nb = (n + step - 1) // step
    keys = (np.arange(n) // step) * width + cube
    histogram = np.bincount(keys, minlength=nb*width).reshape(nb, width)
    cumulative = (weights @ histogram.astype(float).T).cumsum(axis=1)
    total = cumulative[:, -1].astype(np.int64)
    if (total <= 0).any():
        raise ValueError("Empty resampled group")
    ix = np.arange(len(weights))

    def at(rank):
        group = (cumulative <= rank[:, None]).sum(axis=1)
        prev = np.where(group > 0, cumulative[ix, group-1], 0)
        start = step * group
        positions = np.minimum(start[:, None] + np.arange(step), n-1)
        # Replication of the last value only pads beyond the true final rank.
        local = weights[ix[:, None], cube[positions]].cumsum(axis=1)
        within = (local <= (rank-prev)[:, None]).sum(axis=1)
        return values[start + within]

    return .5 * (at((total-1)//2) + at(total//2))


def _totals(data, index, size):
    counts = np.bincount(index, minlength=size)
    sums = np.column_stack([np.bincount(index, weights=x, minlength=size)
                            for x in data.T])
    return sums, counts


def _analyze(d_xyz, mesh, scores, names, candidate, primary, mesh_names,
             side, draws, seed, min_cubes, direction):
    _, cube = np.unique(np.floor((d_xyz + .5)/side).astype(np.int64),
                        axis=0, return_inverse=True)
    cube = cube.ravel()
    nc = int(cube.max()) + 1
    others = [x for x in names if x != candidate]
    diffs = direction*(scores[:, names.index(candidate), None] -
                       scores[:, [names.index(x) for x in others]])
    data = np.column_stack([scores, diffs])
    groups = [np.flatnonzero(mesh == key) for key in mesh_names]
    global_sum, occupancy = _totals(data, cube, nc)
    cube_mean = global_sum / occupancy[:, None]
    pieces = [_totals(data[g], cube[g], nc) for g in groups]
    sizes = [int(np.count_nonzero(count)) for _, count in pieces]
    observed = {
        "equal_mesh_mean": np.mean([data[g].mean(0) for g in groups], axis=0),
        "equal_cube_mean": cube_mean.mean(0),
        "pooled_paired_median": np.median(diffs, axis=0),
        "mean_mesh_paired_medians": np.mean([np.median(diffs[g], axis=0)
                                               for g in groups], axis=0),
    }
    report = dict(cube_size=side, occupied_cubes=nc,
                  cubes_by_mesh=dict(zip(mesh_names, sizes)),
                  attempted_draws=draws, missing_mesh_draws=0,
                  methods={k:{} for k in names},
                  contrasts={k:{} for k in others})
    rng = np.random.default_rng(seed)
    samples = {field:[] for field in observed}
    # Restrict scratch storage for large grids. One draw is one resample of nc
    # unique cube addresses with replacement, not one draw per mesh.
    batch = min(1000, max(1, 1_000_000 // nc))
    for offset in range(0, draws, batch):
        m = min(batch, draws-offset)
        keys = rng.integers(nc, size=(m, nc)) + np.arange(m)[:, None]*nc
        mult = np.bincount(keys.ravel(), minlength=m*nc).reshape(m,nc).astype(float)
        keep = np.logical_and.reduce([mult @ count > 0 for _,count in pieces])
        report["missing_mesh_draws"] += int((~keep).sum())
        mult = mult[keep]
        if not len(mult):
            continue
        samples["equal_mesh_mean"].append(np.mean(
            [(mult @ sums) / (mult @ count)[:, None] for sums,count in pieces],0))
        samples["equal_cube_mean"].append(mult @ cube_mean / nc)
        samples["pooled_paired_median"].append(np.column_stack(
            [_weighted_median(x, cube, mult) for x in diffs.T]))
        samples["mean_mesh_paired_medians"].append(np.mean([
            np.column_stack([_weighted_median(x[g], cube[g], mult) for x in diffs.T])
            for g in groups],0))

    valid = draws - report["missing_mesh_draws"]
    report["valid_draws"] = valid
    issues = []
    if nc < min_cubes:
        issues.append("few occupied cubes")
    if min(sizes) < 2:
        issues.append("a mesh occupies only one cube")
    if valid < .95*draws:
        issues.append("more than 5 percent of draws omit a mesh")
    if valid < 1000:
        issues.append("fewer than 1000 usable draws")
    report["intervals_suppressed"] = issues
    samples = {field:np.vstack(parts) for field,parts in samples.items() if parts}
    joint = None
    if not issues:
        cols = [len(names)+others.index(k) for k in primary]
        err = (samples["equal_mesh_mean"][:,cols] -
               observed["equal_mesh_mean"][cols])
        joint = float(np.percentile(np.max(abs(err), axis=1),95))
    report["joint_mean_radius95"] = joint
    for field, estimates in observed.items():
        nmethods = len(names) if field.endswith("_mean") else 0
        bounds = np.percentile(samples[field],[2.5,97.5],axis=0) if not issues else None
        for col,est in enumerate(estimates):
            is_method = col < nmethods
            key = names[col] if is_method else others[col-nmethods]
            result = dict(estimate=float(est),ci95=None if issues else bounds[:,col].tolist())
            if field == "equal_mesh_mean" and not is_method and key in primary:
                result["simultaneous95"] = None if issues else [float(est-joint),float(est+joint)]
            report["methods" if is_method else "contrasts"][key][field] = result
    return report


def summarize(mesh_ids, d_xyz, scores, names, candidate="candidate", *,
              primary=None, expected_meshes=None, seed=84127, draws=10000,
              min_cubes=5, higher_is_better=True):
    """Return a JSON-safe dict for fixed N-row common-support data.

    mesh_ids is a length-N vector of three distinct mesh names. d_xyz is
    N x 3 D0 XYZ voxel centers. scores is finite N x K, one method per
    named column. Contrasts are candidate minus comparator, sign-reversed
    when lower scores are better. primary lists comparator names included
    in the simultaneous equal-mesh-mean intervals. Pass expected_meshes
    to require the exact three mesh names, including missing-mesh checks.
    """
    raw_mesh = np.asarray(mesh_ids, dtype=object)
    if raw_mesh.ndim != 1 or raw_mesh.size == 0 or any(
            not isinstance(k,str) or not k.strip() for k in raw_mesh):
        raise ValueError("Expected nonempty string mesh identifiers")
    mesh = raw_mesh.astype(str)
    xyz = np.asarray(d_xyz, dtype=float)
    data = np.asarray(scores, dtype=float)
    names = list(names)
    if xyz.shape!=(len(mesh),3) or data.shape!=(len(mesh),len(names)):
        raise ValueError("Expected paired XYZ and method scores with the same N rows")
    if not np.isfinite(data).all() or not np.isfinite(xyz).all():
        raise ValueError("Non-finite rows must be resolved in the common-support audit")
    if any(not isinstance(k,str) or not k for k in names) or len(set(names))!=len(names):
        raise ValueError("Method names must be distinct nonempty strings")
    if candidate not in names or len(names)<2:
        raise ValueError("Need candidate and at least one comparator")
    groups = sorted(set(mesh.tolist()))
    if len(groups)!=3 or (expected_meshes is not None and sorted(expected_meshes)!=groups):
        raise ValueError("All three expected meshes must have nonempty paired data")
    others = [k for k in names if k!=candidate]
    if isinstance(primary, str):
        primary = [primary]
    primary = others if primary is None else list(primary)
    if not primary or not set(primary)<=set(others) or len(primary)!=len(set(primary)):
        raise ValueError("Primary list must contain distinct comparator names")
    if not isinstance(draws,(int,np.integer)) or draws<1 or min_cubes<2:
        raise ValueError("Invalid bootstrap configuration")
    out = dict(rows=len(mesh), rows_by_mesh={g:int((mesh==g).sum()) for g in groups},
               candidate=candidate, primary=primary, seed=int(seed), draws=int(draws),
               higher_is_better=bool(higher_is_better))
    for side in (256,512):
        out[str(side)] = _analyze(xyz,mesh,data,names,candidate,primary,groups,side,
                                  int(draws),int(seed),min_cubes,1 if higher_is_better else -1)
    return out
