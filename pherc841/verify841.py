"""Offline check of the root PHerc.841 release. Companion studies verify separately."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
from collections import Counter


def check(folder):
    root=Path(folder).resolve()
    ledger=json.loads((root/"release-lock.json").read_bytes())
    for name,want in ledger["lf_sha256"].items():
        key=PurePosixPath(name)
        if key.is_absolute() or ".." in key.parts or ":" in name or chr(92) in name:
            raise ValueError("Nonportable release member")
        path=root/name
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError("Unexpected release link")
        data=path.read_bytes().replace(b"\r\n",b"\n")
        if hashlib.sha256(data).hexdigest()!=want:
            raise ValueError(f"File differs from release lock: {name}")
        if name.endswith(".py"):
            compile(data,name,"exec")
        if name.endswith(".json"):
            json.loads(data)
    with (root/"training/evidence/attempts.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    stats=Counter((r["role"],r["accepted"]) for r in rows)
    if stats!={("dev","1"):135,("dev","0"):57,("train","1"):1513,("train","0"):755}:
        raise ValueError("Attempt totals differ")
    arrays=json.loads((root/"model.json").read_bytes())["arrays"]
    fit=json.loads((root/"training/evidence/refit.json").read_bytes())
    for name,info in arrays.items():
        if (ledger["lf_sha256"][info["file"]]!=info["sha256"] or
                fit["grids"][name]["sha256"]!=info["sha256"] or fit["grids"][name]["max_error"]):
            raise ValueError("Refitted grids differ from deployment")
    return dict(files=len(ledger["lf_sha256"]),grids=len(arrays),attempts=len(rows),
                index_sha256=ledger["lf_sha256"]["model.json"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    print(json.dumps(check(parser.parse_args().root),indent=2))
