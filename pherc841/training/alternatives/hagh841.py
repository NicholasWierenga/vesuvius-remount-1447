"""Use hagh04's two separate catalogue matrices in their stated XYZ directions."""
import json
import numpy as np
from .records841 import checked

D, F = "20250821151531", "20260319124803"


class Hagh841:
    def __init__(self, records):
        matrices = {(r["from_volume_id"], link["to_volume_id"]): np.asarray(link["matrix"], "f8")
                    for r in records for link in r["transforms"]}
        self.df = matrices[D, F]
        self.fd = matrices[F, D]
        if self.df.shape != (3, 4) or self.fd.shape != (3, 4):
            raise ValueError("Expected two 3 x 4 affines")

    def forward(self, xyz):
        return np.asarray(xyz, dtype="f8") @ self.df[:, :3].T + self.df[:, 3]

    def inverse(self, xyz):
        return np.asarray(xyz, dtype="f8") @ self.fd[:, :3].T + self.fd[:, 3]


def load_model(path=None):
    return Hagh841(json.loads(checked("hagh", path)))
