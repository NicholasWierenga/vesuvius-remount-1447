"""Global XYZ affine published by yuichi916, fine to survey."""
import json
import numpy as np
from .records841 import checked


class Yuichi841:
    def __init__(self, matrix):
        self.a = np.asarray(matrix, dtype="f8")
        if self.a.shape != (3, 4):
            raise ValueError("Expected a 3 x 4 affine")
        self.inv = np.linalg.inv(self.a[:, :3])

    def forward(self, xyz):
        return (np.asarray(xyz, dtype="f8")-self.a[:, 3]) @ self.inv.T

    def inverse(self, xyz):
        return np.asarray(xyz, dtype="f8") @ self.a[:, :3].T + self.a[:, 3]


def load_model(path=None):
    return Yuichi841(json.loads(checked("yuichi", path))["transformation_matrix"])
