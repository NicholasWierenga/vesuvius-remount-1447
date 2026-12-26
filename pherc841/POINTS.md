## Transform a private CSV of points

Start in `pherc841/` after the [first query](README.md#first-query). Put `points.csv` in a private `../../pherc841-work/` directory beside the repository, or substitute your own paths. Choose unused output names. The input is UTF-8 with the exact header `id,x,y,z`. Each row needs a nonempty ID and three finite XYZ voxel-center coordinates. Order, leading zeros in IDs, duplicate IDs and quoted names are preserved.

```sh
python points841.py --model model.json --source D0 --target F2 --input ../../pherc841-work/points.csv --out ../../pherc841-work/fine.csv
python points841.py --model model.json --source F2 --target D0 --input ../../pherc841-work/fine.csv --out ../../pherc841-work/back.csv
```

D0 is the survey at level zero. F0 and F2 are the fine acquisition at levels zero and two. Choose F0 in place of F2 for full-resolution coordinates. The conversion is F2 = (F0 + 0.5) / 4 − 0.5. Coordinates remain fractional and unclipped. A forward/reverse trip can inherit a small residual from the published reverse map.

The output includes the ID, mapped XYZ, source and target frames, `support_weight`, and three flags. Support is evaluated at the input D0 point for forward queries and at the solved output D0 point for reverse queries. It measures the correction's spatial support. Zero means the correction is inactive. It does not measure accuracy or CT validity.

`source_oob` and `target_oob` mark coordinates outside the center range [0, size−1] on any requested grid axis. `f0_oob` separately checks the native fine extent because the last F2 cell is partially padded. Flagged rows remain in the CSV. No image is read. Keep point lists and mapped coordinates private.
