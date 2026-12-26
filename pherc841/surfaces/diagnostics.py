"""Additional public-map mean on the existing R2 lag references, descriptive only."""
from pathlib import Path
import json
import numpy as np


def calculate(source):
    raw=json.loads(Path(source).read_bytes())
    rows=[s for s in raw["rows"] if s["lag"]["status"]=="ok"]
    names=["official","atlas","midpoint"]+(["candidate"] if raw["model_sha"] else [])
    report={"definition":"Absolute normal residual in micrometers at accepted R2 lag references",
            "scope":"Point-only sensitivity added after public control replay, outside primary rule",
            "attempted":len(raw["rows"]), "eligible":len(rows)}
    for key in ("all","strict"):
        metrics={m:[] for m in names}
        for s in rows:
            maps=s["methods"]
            if key=="strict" and (not s["positive_lag"] or not all(maps[m]["positive_rays"]
                    and maps[m]["rays"]["center_status"]=="ok" for m in names if m!="midpoint")):
                continue
            reference=s["lag"]["lag_f2"]
            # A linear projection commutes with taking the mean of the two full coordinates.
            for m in names:
                dist=(maps["official"]["change_normal"]+maps["atlas"]["change_normal"])/2 if m=="midpoint" else maps[m]["change_normal"]
                metrics[m].append(abs(dist-reference)*9.612)
        report[key]={m:dict(n=len(v),median=float(np.median(v)) if v else None,
                            p90=float(np.percentile(v,90)) if v else None) for m,v in metrics.items()}
    return report


if __name__=="__main__":
    import sys
    path=Path(sys.argv[1])
    stats=calculate(path/"rows.json")
    with (path/"mean_point.json").open("x",encoding="utf8") as f:
        json.dump(stats,f,indent=2,allow_nan=False)
