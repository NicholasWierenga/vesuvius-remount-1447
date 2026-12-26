"""Cross-check compressed bootstrap against literal row replication on fake grids."""
import json
import unittest
import numpy as np
from .paired_stats import summarize, _weighted_median


def fixture():
    rng=np.random.default_rng(314)
    names=['atlas','candidate','R2','affine']
    labels=[]; xyz=[]; data=[]
    for cube in range(12):
        for j,key in enumerate(('north','east','arc')):
            # Pronounced density imbalance across correlated mesh/cube rows.
            n=1+((j+3)*(cube+1))%7
            for i in range(n):
                labels.append(key)
                xyz.append([256*cube+3+j,100+i,17])
                a,b=rng.normal(size=2)
                data.append([a, a+cube/20+j/20, b, 2*a-b])
    return np.array(labels),np.array(xyz),np.array(data),names


class Bootstrap(unittest.TestCase):
    def test_weighted_median(self):
        rng=np.random.default_rng(13)
        for n in (1,2,7,19,117,1021):
            x=rng.integers(-20,20,size=n)
            cube=rng.integers(9,size=n)
            w=rng.multinomial(9,np.full(9,1/9),size=50)
            keep=w[:,cube].sum(axis=1)>0
            w=w[keep]
            correct=[np.median(np.repeat(x,freq[cube])) for freq in w]
            np.testing.assert_array_equal(_weighted_median(x,cube,w),correct)

    def test_literal_shared_bootstrap_and_simultaneous(self):
        labels,xyz,data,names=fixture()
        out=summarize(labels,xyz,data,names,primary=['R2','atlas'],draws=1003)
        json.dumps(out,allow_nan=False)
        for side in (256,512):
            r=out[str(side)]
            self.assertFalse(r['intervals_suppressed'])
            self.assertEqual(r['occupied_cubes'],3072//side)
            n=r['occupied_cubes']
            cube=(xyz[:,0]//side).astype(int)
            d=data[:,1,None]-data[:,[0,2,3]]
            def literal(pick):
                z=d[pick]
                by=[z[labels[pick]==m] for m in np.unique(labels)]
                return np.array([np.mean([t.mean(0) for t in by],0),
                                 np.median(z,axis=0),
                                 np.mean([np.median(t,axis=0) for t in by],0)])
            target=literal(np.arange(len(labels)))
            rng=np.random.default_rng(84127)
            seq=rng.integers(n,size=(1003,n))
            vals=[literal(np.concatenate([np.flatnonzero(cube==k) for k in draw])) for draw in seq]
            expected=np.percentile(vals,[2.5,97.5],axis=0)
            bycube=np.array([d[cube==k].mean(0) for k in range(n)])
            cube_expected=np.percentile(bycube[seq].mean(1),[2.5,97.5],axis=0)
            radius=np.percentile(np.abs(np.asarray(vals)[:,0,:2]-target[0,:2]).max(axis=1),95)
            self.assertAlmostEqual(r['joint_mean_radius95'],radius)
            for j,key in enumerate(('atlas','R2','affine')):
                x=r['contrasts'][key]
                for i,metric in enumerate(('equal_mesh_mean','pooled_paired_median','mean_mesh_paired_medians')):
                    self.assertAlmostEqual(x[metric]['estimate'],target[i,j])
                    np.testing.assert_allclose(x[metric]['ci95'],expected[:,i,j],rtol=0,atol=1e-12)
                np.testing.assert_allclose(x['equal_cube_mean']['ci95'],cube_expected[:,j],rtol=0,atol=1e-12)
                if j<2:
                    np.testing.assert_allclose(x['equal_mesh_mean']['simultaneous95'],
                                               target[0,j]+np.array([-radius,radius]),atol=1e-12)
                else:
                    self.assertNotIn('simultaneous95',x['equal_mesh_mean'])

    def test_degenerate_or_invalid_inputs(self):
        mesh,xyz,d,names=fixture()
        with self.assertRaises(ValueError):summarize(mesh,xyz,d,names,expected_meshes=['north','east','bad'])
        with self.assertRaises(ValueError):summarize(mesh[:4],xyz[:4],d[:4],names)
        with self.assertRaises(ValueError):summarize(mesh,xyz,d,names,primary=['R2','R2'])
        for val in (None, np.nan, '   '):
            keys=mesh.astype(object)
            keys[keys=='north']=val
            with self.assertRaises(ValueError):summarize(keys,xyz,d,names)
        bad=d.copy();bad[0,0]=np.nan
        with self.assertRaises(ValueError):summarize(mesh,xyz,bad,names)
        with self.assertRaises(ValueError):summarize(mesh,xyz[:,:2],d,names)
        weak=summarize(mesh,np.zeros_like(xyz),d,names,draws=1100)['256']
        self.assertTrue(weak['intervals_suppressed'])
        self.assertIsNone(weak['joint_mean_radius95'])
        self.assertIsNone(weak['contrasts']['R2']['equal_mesh_mean']['ci95'])

    def test_missing_mesh_and_signed_benefit(self):
        mesh,xyz,d,names=fixture()
        # A mesh with only one occupied cube is deliberately fragile.
        xyz[mesh=='arc']=xyz[0]
        a=summarize(mesh,xyz,d,names,draws=1500)
        b=summarize(mesh,xyz,d,names,draws=1500,higher_is_better=False)
        for side in ('256','512'):
            self.assertGreater(a[side]['missing_mesh_draws'],0)
            self.assertTrue(a[side]['intervals_suppressed'])
            self.assertAlmostEqual(a[side]['contrasts']['R2']['equal_mesh_mean']['estimate'],
                                   -b[side]['contrasts']['R2']['equal_mesh_mean']['estimate'])

    def test_half_voxel_cube_assignment(self):
        xyz=np.array([[255.4999,100,5],[255.5,100,5],[255.7,100,5]])
        out=summarize(['a','b','c'],xyz,np.zeros((3,2)),['candidate','R2'],draws=12)
        self.assertEqual(out['256']['occupied_cubes'],2)
        self.assertEqual(out['512']['occupied_cubes'],1)


if __name__=='__main__':
    unittest.main(verbosity=2)
