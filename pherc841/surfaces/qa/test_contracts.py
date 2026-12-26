"""Synthetic geometry and support checks. No scan files or downloads."""
import unittest
import numpy as np
from .contracts import (F0_XYZ, F2_XYZ, check_uv, f0, f2, footprint,
                          in_box, paired_audit, taps, trilinear)


class Synthetic(unittest.TestCase):
    def test_frames(self):
        zyx=np.array([3781,7618,7618])
        self.assertEqual(tuple(zyx[::-1]),F2_XYZ)
        p=np.array([3.25,41.5,52.125])
        np.testing.assert_array_equal(f0(p),[14.5,167.5,210.0])
        np.testing.assert_array_equal(f2(f0(p)),p)
        np.testing.assert_array_equal(f0(p)/4-p,[.375]*3)
        self.assertTrue(in_box([0,0,0],F0_XYZ))
        self.assertFalse(in_box(f2([0,0,0]),F2_XYZ))
        # The padded last plane must not create native-coordinate support.
        highest=np.array(F2_XYZ)-1
        self.assertTrue(in_box(highest,F2_XYZ))
        self.assertFalse(in_box(f0(highest),F0_XYZ))

    def test_xyz_into_zyx_and_zero_values(self):
        z,y,x=np.indices((11,9,7))
        image=100*z+10*y+x
        self.assertEqual(trilinear(image,[1.25,2.5,4.75]),501.25)
        arr=np.zeros((2,2,2),np.uint8)
        arr[1,1,1]=200
        self.assertEqual(trilinear(arr,[.5]*3),25.)
        with self.assertRaises(ValueError):
            trilinear(arr,[-.000001,0,0])

    def test_signed_and_sentinel_uv(self):
        y,x=np.indices((4,7))
        grid=np.stack([10.+x,21.+y,3.*x-y],axis=-1)
        valid=np.ones((4,7),bool)
        valid[0,0]=False
        valid[1,2]=False
        template=np.zeros_like(grid,dtype=np.float32)
        template[0,0]=(-1.,-1.,-1.)
        def mapping(p):return p*np.array([5.,8.,2.])+np.array([90,10,-1.])
        actual=template.copy()
        actual[valid]=mapping(grid[valid])
        def check(out,mask=valid):return check_uv(grid,valid,template,out,mask,mapping)
        status=check(actual)
        self.assertEqual(status['protected'],2)
        self.assertGreater(status['signed_negative_z'],0)
        self.assertLess(status['native_in_bounds'],status['assigned'])
        wrong=valid.copy();wrong[3,0]=False
        with self.assertRaises(AssertionError):check(actual,wrong)
        replacements=[]
        for i,j in ((0,0),(1,2)):
            broken=actual.copy()
            broken[i,j,0]+=1
            replacements.append(broken)
        clipped=actual.copy()
        clipped[valid]=np.maximum(clipped[valid],0)
        replacements.extend([clipped,actual[::-1],actual[...,::-1],actual.transpose(1,0,2)])
        for v in replacements:
            with self.assertRaises(AssertionError):check(v)

    def test_full_footprint_not_center_only(self):
        p=(127.25,191.25,255.75)
        vox=taps(p)
        self.assertEqual(len(vox),8)
        allblocks={tuple(x//64 for x in q) for q in vox}
        roles={('F',b):'surface' for b in allblocks}
        _,blocks,bad=footprint('F',[p],roles)
        self.assertEqual(blocks,allblocks)
        self.assertFalse(bad)
        roles['F',(2,3,4)]='reserve'
        self.assertIn('role',footprint('F',[p],roles)[2])
        # A profile sample beyond the nearest point introduces a new block.
        center=(120.,180.,240.)
        self.assertFalse(footprint('F',[center],roles)[2])
        self.assertIn('role',footprint('F',[center,p],roles)[2])
        self.assertIn('role',footprint('D',[center],roles)[2])
        self.assertEqual(taps((127.,191.,255.)),{(127,191,255)})

    def test_near_exclusion_and_padded_edge(self):
        # Center at max-axis distance 160.25 escapes the center-only test.
        # One of the F2 interpolation taps is at exactly 160 and must fail.
        p=(500.25,501.5,501.5)
        banned=(340.,501.,501.)
        roles={('F',(7,7,7)):'surface'}
        self.assertGreater(max(abs(x-y) for x,y in zip(p,banned)),160)
        self.assertEqual(footprint('F',[p],roles,[banned])[2],{'excluded tap'})
        converted=tuple(f2(f0(banned)))
        self.assertEqual(footprint('F',[p],roles,[converted])[2],{'excluded tap'})
        self.assertFalse(footprint('F',[(501.,501.,501.)],roles,[banned])[2])
        p=(100.,300.,3780.)
        bad=footprint('F',[p],{('F',(1,4,59)):'surface'})[2]
        self.assertEqual(bad,{'partial block','F0 center bounds'})
        self.assertIn('array bounds',footprint('D',[(-.125,4.,6.)],{})[2])

    def test_shared_support_and_cluster_accounting(self):
        # 100 repeated samples in one cube must not swamp a second cube.
        eligible=np.ones(104,bool)
        eligible[-1]=False
        group=np.r_[np.zeros(100,int),np.ones(4,int)]
        results=np.r_[np.full(100,.1),-.3,np.nan,np.nan,np.nan]
        a=np.ones(104,bool);a[-2]=False
        b=np.ones(104,bool);b[-3]=False
        out=paired_audit(eligible,dict(R2=a,new=b),results,group)
        self.assertEqual(out['source_eligible'],103)
        self.assertEqual(out['method_support'],{'R2':102,'new':102})
        self.assertEqual(out['paired'],101)
        self.assertEqual(out['lost'],2)
        self.assertEqual(out['groups'],2)
        self.assertAlmostEqual(out['mean_group_delta'],-.1)
        self.assertGreater(np.nanmean(results),0)
        with self.assertRaises(AssertionError):
            paired_audit(eligible,dict(R2=a),results,group)

    def test_shift_is_not_contrast_inversion(self):
        rng=np.random.default_rng(841)
        source=rng.uniform(10.,190.,size=64)
        target=2*np.roll(source,3)+1
        lags=range(-5,6)
        scores=[np.corrcoef(source[8:-8],target[8+i:56+i])[0,1] for i in lags]
        self.assertEqual(lags[np.argmax(scores)],3)
        self.assertAlmostEqual(max(scores),1.)
        self.assertAlmostEqual(np.corrcoef(source[8:-8],-target[11:59])[0,1],-1.)


if __name__=='__main__':
    unittest.main(verbosity=2)
