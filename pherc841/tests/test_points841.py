"""Synthetic API and CSV checks. Requires the predictor imports, no model file."""
import csv

import numpy as np
import pytest

from points841 import OUTPUT, convert, transform


class Synthetic:
    class prior:
        @staticmethod
        def inverse(fine):
            return (fine-1.5)/4 + 2

    @staticmethod
    def forward(d):
        return 4*d+1.5

    @staticmethod
    def inverse(fine):
        return (fine-1.5)/4

    @staticmethod
    def support(x):
        return np.clip(x[:, 0]/10., 0., 1.)


def test_center_convention_and_inverse_gate():
    p = np.array([[1., 2., 3.], [4.5, 1.2, 1.]])
    for frame in ("F0", "F2"):
        y, support, flags = transform(Synthetic, p, "D0", frame)
        np.testing.assert_allclose(y, 4*p+1.5 if frame == "F0" else p)
        np.testing.assert_allclose(support, [.1, .45])
        assert not flags.any()
        raw, reverse_support, _ = transform(Synthetic, y, frame, "D0")
        np.testing.assert_allclose(raw, p)
        np.testing.assert_allclose(reverse_support, [.1, .45])
        fine = 4*p + 1.5
        prior_weight = Synthetic.support(Synthetic.prior.inverse(fine))
        assert not np.array_equal(reverse_support, prior_weight)


def test_nominal_f2_edge_and_no_clipping():
    p = [[7617, 0, 0], [-.01, 2, 3], [4, 5, 3781]]
    out, _, flags = transform(Synthetic, p, "F2", "D0")
    np.testing.assert_allclose(out, p)
    assert flags.tolist() == [[False, False, True], [True, True, False], [True, False, True]]
    _, _, at_end = transform(Synthetic, [[7702, 7702, 19399]], "D0", "F0")
    assert at_end.tolist() == [[False, True, True]]


def test_csv_reuse_order_and_no_overwrite(tmp_path):
    src = tmp_path/"in.csv"
    dst = tmp_path/"out.csv"
    inv = tmp_path/"inverse.csv"
    src.write_text('id,x,y,z\n001,1,2.4,0\n"a,b",2,0,3\n001,1e-1,-1,0\n', encoding="utf-8-sig")
    result = convert(Synthetic, "D0", "F2", src, dst)
    assert result["rows"] == 3 and result["source_oob"] == 1
    convert(Synthetic, "F2", "D0", dst, inv)
    with inv.open(encoding="utf-8", newline="") as f:
        header, *rows = csv.reader(f)
    assert header == OUTPUT
    assert [r[0] for r in rows] == ["001", "a,b", "001"]
    np.testing.assert_allclose([list(map(float,r[1:4])) for r in rows], [[1,2.4,0],[2,0,3],[.1,-1,0]])
    with pytest.raises(FileExistsError):
        convert(Synthetic, "D0", "F2", src, dst)
    with pytest.raises(ValueError):
        convert(Synthetic, "F0", "D0", dst, tmp_path/"bad.csv")


@pytest.mark.parametrize("bad", ["", "x,y,z\n1,2,3", "id,x,y,z\n", "id,x,y,z\n,1,2,3",
                                 "id,x,y,z\nx,NaN,2,3", "id,x,y,z\nx,1,inf,2", "id,x,y,z\na,1,2",
                                 "id,x,y,z\nx,1,2,3,4", 'id,x,y,z\n"unclosed,1,2,3',
                                 "id,x,y,z\n" + "x,1,2,3\n"*2049 + "x,bad,2,3"])
def test_malformed_input_is_not_installed(tmp_path, bad):
    src = tmp_path/"input.csv"
    src.write_text(bad, encoding="utf-8")
    with pytest.raises((ValueError, csv.Error)):
        convert(Synthetic, "D0", "F2", src, tmp_path/"out.csv")
    assert list(tmp_path.iterdir()) == [src]


def test_disallow_same_acquisition_and_overflow():
    with pytest.raises(ValueError):
        transform(Synthetic, [[1,2,3]], "F0", "F2")
    with pytest.raises((ValueError, FloatingPointError)):
        transform(Synthetic, [[1.e308,0,0]], "D0", "F0")
