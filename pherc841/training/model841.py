"""Offline PHerc.841 model. Coordinates are absolute level-zero XYZ centers."""
from pathlib import Path
import hashlib, json, os
import numpy as np
from field.field841 import load as load_field
from official.r2 import load as load_prior

VERSION="PHerc0841.full-r2-d0-residual.1"
PARAMETERS=Path(os.environ.get("PHERC841_CACHE",Path.cwd()/"cache"/"pherc841"))/"records"/"map_transform.json"


def _points(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all():
        raise ValueError("Expected finite N by 3 XYZ")
    return x


class Registered:
    def __init__(self, prior, field):
        self.prior=prior
        self.field=field
    def forward(self,xyz):
        return self.prior.forward(self.field.forward(_points(xyz)))
    def inverse(self,xyz):
        return self.field.inverse(self.prior.inverse(_points(xyz)))
    def support(self, xyz):
        return self.field.predict(_points(xyz),return_support=True)[1]


def save_model(path,field,prior_path=PARAMETERS):
    """Use a checked adjacent official map, without copying its correspondence records."""
    path=Path(path).resolve()
    path.parent.mkdir(exist_ok=True,parents=True)
    prior_path=Path(prior_path).resolve()
    load_prior(prior_path)
    import os
    record=dict(format=VERSION,prior=os.path.relpath(prior_path,path.parent).replace(chr(92),"/"),
                prior_sha256=hashlib.sha256(prior_path.read_bytes()).hexdigest(),field=field.to_dict())
    with path.open("x",encoding="utf8") as f:
        json.dump(record,f,separators=(",",":"),allow_nan=False)
        f.write("\n")


def load_model(path):
    path=Path(path).resolve()
    record=json.loads(path.read_text(encoding="utf8"))
    if record["format"]!=VERSION:
        raise ValueError("Expected a D0 residual on full official R2")
    source=path.parent/record["prior"]
    if hashlib.sha256(source.read_bytes()).hexdigest()!=record["prior_sha256"]:
        raise ValueError("R2 parameter file differs")
    return Registered(load_prior(source),load_field(record["field"]))
