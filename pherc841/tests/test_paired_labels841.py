"""CPU-only paired categorical transfer tests. All annotations are synthetic."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from model841 import load_model
from nonlinear_labels import pull_labels
from paired_labels841 import D0_SHAPE, F0_SHAPE, iter_pairs, main, pull_pair

MODEL = Path(os.environ.get("PHERC841_TEST_MODEL","model.json"))
DEFAULT=Path("prior.json") if Path("prior.json").is_file() else Path(
    os.environ.get("PHERC841_CACHE","cache/pherc841"))/"records"/"map_transform.json"
PRIOR = Path(os.environ.get("PHERC841_TEST_PRIOR",DEFAULT))
HERE = Path(__file__).resolve().parent


class Markers:
    shape = D0_SHAPE
    dtype = np.dtype("int64")

    def __init__(self):
        self.reads = 0

    def __getitem__(self, region):
        self.reads += 1
        z,y,x = np.ogrid[region]
        ids = ((z*7703+y)*7703+x).astype(self.dtype)
        return np.ma.array(ids,mask=ids%11==2)


@unittest.skipUnless(MODEL.is_file() and PRIOR.is_file(),"Set PHERC841_TEST_MODEL and PHERC841_TEST_PRIOR")
class Pairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=load_model(MODEL, PRIOR)
        cls.start=np.asarray((7000,12345,14987))
        cls.dims=(17,19,23)
        center=cls.m.prior.inverse((cls.start[::-1]+8)[None,:])[0,::-1]
        cls.crop_start=np.floor(center).astype(int)-4
        z,y,x=np.indices((9,11,8))
        cls.crop=((37*z+3*y+11*x)%401).astype("uint16")

    def paired(self, src, start, dims, level, **opts):
        out = pull_pair(src,self.m,start,dims,level=level,**opts)
        dense = pull_pair(src,self.m,start,dims,level=level,direct=True,**opts)
        for key in ("official","official_valid","candidate","candidate_valid","changed","common"):
            np.testing.assert_array_equal(getattr(out,key),getattr(dense,key))
        return out

    def test_single_read_and_mask_handling(self):
        src=Markers()
        paired=pull_pair(src,self.m,self.start,self.dims)
        self.assertEqual(src.reads,1)
        self.assertEqual(paired.stats["source_reads"],1)
        for name,m in (("official",self.m.prior),("candidate",self.m)):
            ref=pull_labels(src,m,self.start,self.dims,image_shape0_zyx=F0_SHAPE)
            np.testing.assert_array_equal(ref.labels,getattr(paired,name))
            np.testing.assert_array_equal(ref.valid,getattr(paired,name+"_valid"))
        self.assertTrue((~paired.common).any())
        self.assertFalse(paired.changed[~paired.common].any())
        self.assertTrue((paired.official_valid!=paired.candidate_valid).any())

    def test_level_two_asymmetric_and_thin_shapes(self):
        for shape in [(1,1,1),(1,9,11),(16,8,1),(13,15,12),(3,7,9)]:
            p = self.paired(Markers(),self.start//4,shape,2)
            self.assertEqual(p.stats["mode"],"bounded")

    def test_local_crop_and_literal_unknown(self):
        origin = self.crop_start + (0,0,4)
        out=self.paired(self.crop,self.start,self.dims,0,
                        source_origin_zyx=origin,ignore_value=4,read_limit=12)
        self.assertTrue(out.common.any())
        self.assertTrue((~out.common).any())
        self.assertGreater(out.stats["source_reads"],1)
        # Independent nearest gather on the cropped label array.
        xyz=(np.indices(self.dims).reshape(3,-1).T+self.start)[:,::-1]
        for name,m in (("official",self.m.prior),("candidate",self.m)):
            j=np.floor(m.inverse(xyz)[:,::-1]+.5).astype(int)-origin
            valid=((j>=0)&(j<self.crop.shape)).all(1)
            expected=np.zeros(len(j),dtype=self.crop.dtype)
            expected[valid]=self.crop[tuple(j[valid].T)]
            valid &= expected!=4
            expected[~valid]=0
            np.testing.assert_array_equal(expected,getattr(out,name).ravel())
            np.testing.assert_array_equal(valid,getattr(out,name+"_valid").ravel())

    def test_partial_edge_and_empty(self):
        src=Markers()
        empty=self.paired(src,(-9,0,0),(8,3,5),0)
        self.assertEqual(src.reads,0)
        self.assertFalse(empty.common.any())
        partial=self.paired(src,(3779,3881,3972),(3,8,8),2)
        self.assertFalse(partial.official_valid[1:].any())
        self.assertEqual(partial.stats["mode"],"direct")

    def test_tiled_nonuniform_dimensions(self):
        src=Markers()
        expected=self.paired(src,self.start,self.dims,0)
        x=np.empty(self.dims,dtype=np.int64)
        y=np.empty(self.dims,dtype=np.int64)
        hits=np.zeros(self.dims,dtype=np.int32)
        for region,patch in iter_pairs(src,self.m,self.start,self.dims,tile_zyx=(9,11,12)):
            x[region],y[region]=patch.official,patch.candidate
            hits[region]+=1
            np.testing.assert_array_equal(expected.common[region],patch.common)
        np.testing.assert_array_equal(x,expected.official)
        np.testing.assert_array_equal(y,expected.candidate)
        np.testing.assert_array_equal(hits,1)

    def test_valid_background_is_not_missing(self):
        zeros=np.zeros_like(self.crop)
        good=self.paired(zeros,self.start,self.dims,0,source_origin_zyx=self.crop_start)
        none=self.paired(zeros,self.start,self.dims,0,source_origin_zyx=self.crop_start,ignore_value=0)
        self.assertTrue(good.common.any())
        self.assertFalse(none.common.any())

    def test_rejects_misframed_sources(self):
        for source,kw in ((self.crop,{}),(self.crop,dict(source_origin_zyx=(-1,0,0))),
                          (self.crop,dict(source_origin_zyx=D0_SHAPE)),
                          (Markers(),dict(level=1)),(Markers(),dict(read_limit=0))):
            with self.assertRaises(ValueError):
                pull_pair(source,self.m,self.start,self.dims,**kw)
        with self.assertRaises(TypeError):
            pull_pair(self.crop.astype("f4"),self.m,self.start,self.dims,source_origin_zyx=self.crop_start)

    def test_npy_cli_roundtrip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory(dir=HERE) as root:
            src=Path(root)/"source.npy"
            dst=Path(root)/"result.npz"
            np.save(src,self.crop)
            args=["--model",str(MODEL),"--prior",str(PRIOR),"--labels",str(src),
                  "--out",str(dst),"--source-origin-zyx",*map(str,self.crop_start),
                  "--start-zyx",*map(str,self.start),"--shape-zyx",*map(str,self.dims)]
            with contextlib.redirect_stdout(io.StringIO()):
                main(args)
            expected=pull_pair(self.crop,self.m,self.start,self.dims,source_origin_zyx=self.crop_start)
            with np.load(dst,allow_pickle=False) as payload:
                for k in ("official","candidate","official_valid","candidate_valid","changed"):
                    np.testing.assert_array_equal(payload[k],getattr(expected,k))
                self.assertEqual(json.loads(payload["metadata"].item())["mode"],"bounded")
            before=dst.read_bytes()
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                main(args)
            self.assertEqual(before,dst.read_bytes())

    def test_zarr_across_chunk_boundaries(self):
        try:
            import zarr
        except ImportError:
            self.skipTest("Zarr unavailable")
        store=zarr.storage.MemoryStore()
        src=zarr.create_array(store=store,data=self.crop,chunks=(3,4,2),compressors=None)
        x=self.paired(src,self.start,self.dims,0,source_origin_zyx=self.crop_start)
        r=self.paired(self.crop,self.start,self.dims,0,source_origin_zyx=self.crop_start)
        np.testing.assert_array_equal(x.official,r.official)
        np.testing.assert_array_equal(x.candidate,r.candidate)
        np.testing.assert_array_equal(x.common,r.common)


if __name__=="__main__":
    unittest.main()
