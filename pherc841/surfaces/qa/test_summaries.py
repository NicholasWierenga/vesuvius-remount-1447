"""Synthetic-only contract tests for the PHerc. 841 study summaries.

Run python -m pytest -q qa from the checkout root. No scan files are used.
"""
import json
import unittest

import numpy as np

if __package__ and "." in __package__:
    from .. import summarize as report
else:
    import summarize as report

NAMES = ["official", "atlas", "candidate"]
SEGMENTS = report.SEGMENTS


def synthetic_panel():
    """97 made-up observations in 33 occupied cubes shared across three surfaces."""
    rows = []
    for i in range(97):
        j, mesh = divmod(i, 3)
        cube = [5 + j//9, 7 + (j//3)%3, 50 + j%3]
        xyz = (np.array(cube)*256 + [19 + 64*mesh, 72, 35]).tolist()
        site = dict(id=f"synthetic-{i}", segment=SEGMENTS[mesh], cube=cube,
                    d_xyz=xyz, fit_gap=350., published_gap=345., block_gap=340.,
                    lag={"status": "ok"}, positive_lag=True, methods={})
        # Correlated cube deviations, including opposite directions in the
        # two controls, make independent per-method resampling detectable.
        z = (j % 7 - 3) / 100.
        for name, baseline in (("official",.31+z), ("atlas",.37-2*z),
                               ("candidate",.65+z/3), ("official_affine",.22)):
            score = baseline + mesh/25.
            site["methods"][name] = dict(
                texture=dict(status="ok", r=score, raw=score-.07),
                shifted_texture=dict(status="ok", r=score-.03, raw=score-.1),
                rays=dict(center_status="ok", center_r=score-.15),
                shifted_rays=dict(center_status="ok", center_r=score-.18),
                positive_texture=True, positive_rays=True,
                shifted_tex_positive=True, shifted_ray_positive=True,
                residual_f2=1.-score, crest=dict(status="ok"))
        rows.append(site)
    return dict(rows=rows, sites="synthetic-only", blocks="no-data",model_sha="f"*64)


def unavailable(method, shift=False):
    prefix="shifted_" if shift else ""
    method[prefix+"texture"]=dict(status="unavailable",r=None,raw=None)
    method[prefix+"rays"]=dict(center_status="unavailable",center_r=None)
    method["shifted_tex_positive" if shift else "positive_texture"]=False
    method["shifted_ray_positive" if shift else "positive_rays"]=False


def expected_mean(rows,name,metric="r",prefix=""):
    return np.mean([np.mean([r["methods"][name][prefix+"texture"][metric]
                           for r in rows if r["segment"]==s]) for s in SEGMENTS])


class SummaryChecks(unittest.TestCase):
    def test_coverage_swap_blocks_candidate_despite_positive_intervals(self):
        panel=synthetic_panel()
        rows=panel["rows"]
        unavailable(rows[3]["methods"]["candidate"])
        unavailable(rows[5]["methods"]["official"])
        unavailable(rows[8]["methods"]["atlas"])
        out=report.assess(panel)
        result=out["contrasts"]["main_texture"]
        self.assertEqual(result["attempted"],97)
        self.assertEqual(result["n"],94)
        self.assertEqual(result["coverage"],dict.fromkeys(NAMES,96))
        self.assertEqual(sum(result["n_by_segment"].values()),94)
        self.assertTrue(out["criterion"]["equal_or_more"])
        self.assertTrue(min(out["criterion"]["simultaneous_lower"])>0)
        self.assertFalse(out["criterion"]["no_lost_sites"])
        self.assertFalse(out["criterion"]["passed"])
        self.assertEqual(out["texture_reasons"]["candidate"]["unavailable"],1)
        self.assertAlmostEqual(result["methods"]["candidate"]["equal_mesh_mean"],
            expected_mean([r for i,r in enumerate(rows) if i not in (3,5,8)],"candidate"))

    def test_shared_cube_draws_and_joint_bounds(self):
        panel=synthetic_panel()
        rows=panel["rows"]
        out=report.assess(panel)
        self.assertTrue(out["criterion"]["passed"])
        main=out["contrasts"]["main_texture"]
        self.assertEqual(main["n"],97)
        self.assertEqual(main["cubes"],33)
        self.assertEqual(main["inference"]["primary"],NAMES[:2])
        delta=np.array([[s["methods"]["candidate"]["texture"]["r"] -
                         s["methods"][k]["texture"]["r"] for k in NAMES[:2]] for s in rows])
        for side in (256,512):
            # Independent direct multiplication of site weights. The same draw
            # is used across every mesh and both paired differences.
            q=np.floor((np.array([r["d_xyz"] for r in rows])+.5)/side).astype(int)
            keys,index=np.unique(q,axis=0,return_inverse=True)
            index=index.ravel()
            rng=np.random.default_rng(84127)
            picks=rng.integers(len(keys),size=(10000,len(keys)))
            counts=np.stack([np.count_nonzero(picks==i,axis=1) for i in range(len(keys))],axis=1)
            values=[]
            baseline=[]
            for k in range(3):
                w=counts[:,index[k::3]]
                baseline.append(delta[k::3].mean(axis=0))
                self.assertTrue((w.sum(axis=1)>0).all())
                values.append((w @ delta[k::3]) / w.sum(axis=1,keepdims=True))
            expected=np.mean(baseline,axis=0)
            draws=np.mean(values,axis=0)
            joint=np.percentile(np.max(np.abs(draws-expected),axis=1),95)
            block=main["inference"][str(side)]
            self.assertEqual(block["occupied_cubes"],len(keys))
            self.assertEqual(block["valid_draws"],10000)
            self.assertAlmostEqual(block["joint_mean_radius95"],joint)
            for col,key in enumerate(NAMES[:2]):
                record=block["contrasts"][key]["equal_mesh_mean"]
                self.assertAlmostEqual(record["estimate"],expected[col])
                np.testing.assert_allclose(record["ci95"],np.percentile(draws[:,col],[2.5,97.5]),atol=1e-12,rtol=0)
                np.testing.assert_allclose(record["simultaneous95"],expected[col]+np.array([-joint,joint]),atol=1e-12,rtol=0)

    def test_strict_eligibility_and_empty_subsets(self):
        rows=synthetic_panel()["rows"]
        for i,name in enumerate(NAMES):
            rows[i]["methods"][name]["positive_texture"]=False
            rows[i+3]["methods"][name]["positive_rays"]=False
        for m in rows[6]["methods"].values():
            unavailable(m)
        rows[7]["positive_lag"]=False
        rows[8]["lag"]["status"]="ambiguous"
        for m in rows[8]["methods"].values():
            m["residual_f2"]=None
        for metric in ("texture","raw","rays"):
            base=report.summary(rows,NAMES,metric)
            strict=report.summary(rows,NAMES,metric,positive=True)
            self.assertEqual((base["attempted"],base["n"]),(97,96))
            self.assertEqual((strict["attempted"],strict["n"]),(97,93))
            self.assertEqual(strict["coverage"],dict.fromkeys(NAMES,95))
        lag=report.summary(rows,NAMES,"lag",positive=True)
        self.assertEqual(lag["attempted"],97)
        self.assertEqual(lag["n"],91)
        self.assertEqual(lag["coverage"],dict.fromkeys(NAMES,93))
        # Failed rows still count in attempted, including the all-failed case.
        for r in rows:
            r["methods"]["candidate"]["positive_texture"]=False
        none=report.summary(rows,NAMES,"texture",positive=True,bootstrap=True)
        self.assertEqual((none["attempted"],none["n"]),(97,0))
        self.assertEqual(none["coverage"]["candidate"],0)
        self.assertFalse(none.get("inference"))

    def test_exclusions_exact_and_stricter_center_variant(self):
        raw=synthetic_panel()
        rows=raw["rows"]
        rows[0].update(fit_gap=160.,published_gap=160.)
        rows[1].update(fit_gap=250.,published_gap=160.)
        rows[2].update(block_gap=160.)
        rows[3].update(fit_gap=160.00001,published_gap=160.00001,block_gap=160.00001)
        unavailable(rows[4]["methods"]["candidate"])
        out=report.assess(raw)["contrasts"]
        for key,attempted in (("main",97),("without_calibration",96),("without_published",95),("exterior",94)):
            group=out[key+"_texture"]
            self.assertEqual(group["attempted"],attempted)
            self.assertEqual(group["n"],attempted-1)
            self.assertEqual(group["coverage"]["official"],attempted)
            self.assertEqual(group["coverage"]["candidate"],attempted-1)

    def test_same_vertices_for_naive_and_canonical_origin(self):
        rows=synthetic_panel()["rows"]
        for i,key in enumerate(NAMES):
            unavailable(rows[i]["methods"][key])
            unavailable(rows[i+3]["methods"][key],shift=True)
            rows[i+6]["methods"][key]["positive_texture"]=False
            rows[i+9]["methods"][key]["shifted_tex_positive"]=False
        for positive,first in ((False,6),(True,12)):
            canonical=report.summary(rows,NAMES,"texture",positive,"canonical_intersection")
            naive=report.summary(rows,NAMES,"texture",positive,"F0/4")
            self.assertEqual(canonical["coverage"],naive["coverage"])
            self.assertEqual(canonical["n_by_segment"],naive["n_by_segment"])
            self.assertEqual((canonical["n"],naive["n"]),(97-first,97-first))
            for k in NAMES:
                ref=expected_mean(rows[first:],k)
                self.assertAlmostEqual(canonical["methods"][k]["equal_mesh_mean"],ref)
                self.assertAlmostEqual(naive["methods"][k]["equal_mesh_mean"],ref-.03)

    def test_loss_of_mesh_or_panel_fails_closed(self):
        panel=synthetic_panel()
        for s in panel["rows"]:
            if s["segment"]==SEGMENTS[1]:
                unavailable(s["methods"]["candidate"])
        out=report.assess(panel)
        self.assertFalse(out["criterion"]["passed"])
        group=out["contrasts"]["main_texture"]
        self.assertNotIn("inference",group)
        self.assertIsNone(group["methods"]["candidate"]["equal_mesh_mean"])
        panel["rows"][-1]["id"]=panel["rows"][0]["id"]
        with self.assertRaises(ValueError):
            report.assess(panel)

    def test_lag_sign_ties_and_physical_units(self):
        rows=synthetic_panel()["rows"]
        rows[0]["methods"]["candidate"]["residual_f2"]=rows[0]["methods"]["atlas"]["residual_f2"]+5e-11
        rows[1]["methods"]["candidate"]["residual_f2"]=19.0
        x=report.summary(rows,NAMES,"lag")
        r=x["methods"]["atlas"]
        self.assertEqual((r["wins"],r["ties"],r["losses"]),(95,1,1))
        self.assertEqual(x["n"],97)
        self.assertAlmostEqual(r["median_um"],r["median"]*9.612)
        self.assertAlmostEqual(r["p90_um"],r["p90"]*9.612)
        json.dumps(x,allow_nan=False)


if __name__=="__main__":
    unittest.main(verbosity=2)
