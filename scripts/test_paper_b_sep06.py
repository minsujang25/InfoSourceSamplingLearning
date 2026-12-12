"""Synthetic checks of inference, panel alignment, and output formatting."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import paper_b_sep06 as cli
from sep06.feedback import (AUDIT_METRICS, CALENDAR_METRICS, audit_arrays, calendar_arrays)
from sep06.statistics import (ACCOUNT, BOOTSTRAP_SEED, DRAWS, GROUPS, TERMINAL_METRICS,
                              Bootstrap, cell_id, ecdf_grid, effect_catalog, exact_ecdf,
                              grid_ecdf, paired, terminal_metrics)
from paper_b.extension_v8.design import cells as approved_cells


class InferenceTests(unittest.TestCase):
    def test_matched_contrast_and_missingness(self):
        a=np.array([3.,10.,np.nan,100.])
        b=np.array([1.,np.nan,30.,98.])
        boot=Bootstrap(4)
        result=boot.means(paired(((1,a),(-1,b))))
        self.assertEqual(boot.draws,10000)
        self.assertEqual(boot.draws,DRAWS)
        self.assertEqual(result["n_valid"][0],2)
        self.assertEqual(result["n_missing"][0],2)
        self.assertLess(result["n_boot_valid"][0],DRAWS)
        for field in ("estimate","ci_low","ci_high"):
            self.assertEqual(result[field][0],2.)

    def test_pooled_ratio_recomputed_in_every_draw(self):
        boot=Bootstrap(4,draws=1250,rng_seed=BOOTSTRAP_SEED)
        a,ad=np.array([0.,2.,15.,9.]),np.array([0.,4.,20.,10.])
        b,bd=np.array([0.,2.,1.,4.]),np.array([0.,4.,2.,10.])
        result=boot.pooled(((1,a,ad),(-1,b,bd)))
        exact=a.sum()/ad.sum()-b.sum()/bd.sum()
        self.assertAlmostEqual(result["estimate"][0],exact)
        self.assertEqual(result["n_valid"][0],3)
        self.assertEqual(result["n_observed_pairs"][0],4)
        manual=[(w@a)/(w@ad)-(w@b)/(w@bd) for w in boot.weights if w@ad and w@bd]
        np.testing.assert_allclose([result["ci_low"][0],result["ci_high"][0]],
                                   np.quantile(manual,[.025,.975]))
        self.assertEqual(result["n_boot_valid"][0],len(manual))
        undefined=boot.pooled(((1,np.zeros(4),np.zeros(4)),))
        self.assertTrue(np.isnan(undefined["estimate"][0]))
        self.assertEqual(undefined["n_boot_valid"][0],0)

    def test_exact_ecdf_weights_seeds_not_citizens(self):
        values=[np.array([0.,2.,2.]),np.array([3.])]
        x,y=exact_ecdf(values)
        np.testing.assert_array_equal(x,[0.,2.,3.])
        np.testing.assert_allclose(y,[1/6,1/2,1.])
        np.testing.assert_allclose(grid_ecdf(values,np.array([0.,2.,3.])).mean(axis=0),y)
        self.assertIn(2.,ecdf_grid(v for v in values))

    def test_catalog_reuses_exact_sweep_anchors_and_signs(self):
        cells={c.id:asdict(c) for c in approved_cells()}
        e=effect_catalog(cells)
        self.assertEqual(sum(r.name=="level" for r in e),58)
        for suite in ("H","G"):
            j=next(r for r in e if r.suite==suite and r.policy=="J")
            self.assertEqual(len(j.terms),8)
            signs={(cells[c]["policy"],cells[c]["level"]):w for w,c in j.terms}
            self.assertEqual(signs["adaptive","high"],1)
            self.assertEqual(signs["random_adaptive","high"],-1)
            self.assertEqual(signs["random_frozen","low"],-1)
        self.assertEqual({r.axis_value for r in e if r.axis=="epsilon"},{.05,.10,.20,.35,.50})
        x=next(r for r in e if r.axis=="epsilon" and r.axis_value==.35)
        self.assertTrue(all(cells[c]["archive_variant"]=="epsilon35" for _,c in x.terms))

    def test_terminal_strict_thresholds_and_native_zero_denominator(self):
        rows=[]
        for i,group,mu in [(2,1,.5),(3,1,2.),(4,-1,2.1),(5,-1,-.6)]:
            q=0 if i==2 else 1.
            rows.append(dict(citizen=i,group=group,role="citizen",mu=mu,sd=.2,W_jammer=q,
                             Q_immediate=dict(Q_expert=0.,Q_jammer=q,Q_same_peer=0.,Q_other_peer=0.),
                             c_jammer_direct=.2,c_jammer_relayed=.1,gamma=.3,
                             **{k:0. for k in ("innovation",*(x for x in ACCOUNT if x not in
                                                   ("c_jammer_direct","c_jammer_relayed")))}))
        c=dict(suite="H",level="low",h=.50,policy="adaptive",prior_shift=3,jammer_mean=2,epsilon=.05)
        data=terminal_metrics(dict(terminal=rows,topology_slots={str(i):(0,1,3 if i!=3 else 2,
                           4 if i<4 else 2 if i!=5 else 4) for i in range(2,6)}),c)
        pop=dict(zip(TERMINAL_METRICS,data["population"]["values"]))
        self.assertEqual(pop["near_truth_0.50"],.25)
        self.assertEqual(pop["jammer_side_fixed_2.00"],.25)
        self.assertEqual(pop["jammer_side_relative_0.500"],.5)
        self.assertEqual(pop["W_D_citizen_mean"],.75)
        self.assertEqual(data["population"]["pooled"],(3.,3.))


def synthetic_feedback():
    n,horizon=2,3
    term={2:dict(role="gateway"),3:dict(role="ordinary")}
    initial=[dict(citizen=i,role=term[i]["role"],mu=.0,sd=5.,Q_jammer=0.,c_jammer_direct=0.,
                  c_jammer_relayed=0.,gamma=0.) for i in term]
    c,s=[],[]
    for t in range(horizon):
        for i in term:
            audit=t==0 or (i==3 and t==1)
            ordinal=int(i==3 and t>=1)
            c.append(dict(citizen=i,period=t,audit=audit,audit_ordinal=ordinal,
                          mu_pre=.4,mu_post=.5,sd_pre=1.,sd_post=.8,
                          q_jammer=0 if audit else .5,Q_jammer=.5*t,
                          c_jammer_direct=.2,c_jammer_relayed=.1,gamma=.3))
            for src,kind in [(1,"jammer"),(0,"expert" if i==2 else "gateway_peer")]:
                s.append(dict(citizen=i,period=t,source=src,source_class=kind,position_gap=.5,
                              score_pre=.4 if src==1 else .3,score_post=.2 if src==1 else .3,
                              latent_pre=2 if src==1 else 1,latent_post=1 if src==1 else 2,
                              behavior_pre=np.nan,behavior_post=np.nan,
                              substantive_probability=.5,sampling_probability=.5,
                              requested=10,delivered=10 if src==1 else 0,assigned_precision=0.))
    e=[]
    for i,t,o,eligible,why in [(3,0,0,0,"next_audit"),(2,0,0,2,"horizon"),(3,1,1,1,"horizon")]:
        e.append(dict(citizen=i,audit_period=t,audit_ordinal=o,score_pre=.4,score_post=.2,
                      latent_pre=2,latent_post=1,behavior_pre=np.nan,behavior_post=np.nan,
                      eligible_periods=eligible,expected_requests_sum=10.*eligible,
                      first_eligible_period=t+1 if eligible else np.nan,
                      first_period_requests=10 if eligible else np.nan,end_reason=why,
                      no_eligible_period=not eligible))
    cal,relative,role,flag,ordinals=calendar_arrays(pd.DataFrame(c),pd.DataFrame(s),term,initial,horizon)
    return cal,audit_arrays(pd.DataFrame(e),relative,role,flag,ordinals,horizon,2)


class FeedbackTests(unittest.TestCase):
    def test_calendar_targets_and_event_risk_separate(self):
        cal,au=synthetic_feedback()
        cm={m:i for i,m in enumerate(CALENDAR_METRICS)}
        am={m:i for i,m in enumerate(AUDIT_METRICS)}
        np.testing.assert_equal(cal[0,1,1,cm["citizen_periods"]],[2.,1.])
        np.testing.assert_equal(cal[0,2,1,cm["citizen_periods"]],[0.,1.])
        np.testing.assert_equal(cal[0,2,2,cm["citizen_periods"]],[1.,1.])
        np.testing.assert_equal(cal[2,0,1,cm["jammer_behavior_rank_one_post"]],[0.,0.])
        np.testing.assert_equal(au[2,0,am["audit_events"]],[1.,1.])
        np.testing.assert_equal(au[2,0,am["eligible_events"]],[0.,1.])
        np.testing.assert_equal(au[2,0,am["censored_by_next_audit"]],[1.,1.])
        np.testing.assert_equal(au[2,0,am["first_substantive_uptake_any"]],[0.,0.])
        np.testing.assert_equal(au[0,0,am["expected_probability_at_risk_pooled"]],[20.,40.])
        self.assertAlmostEqual(au[2,0,am["relative_score_change"]][0],-.2)
        np.testing.assert_equal(au[1,1,am["audit_events"]],[0.,1.])

    def test_tables_and_figures_on_synthetic_data(self):
        from sep06.plots import write_figures
        cells={c.id:asdict(c) for c in approved_cells()}
        effects=effect_catalog(cells)
        seeds=[1,2]
        term={}
        cal,au=synthetic_feedback()
        calendar,audits={},{}
        for i,(cid,c) in enumerate(cells.items()):
            term[cid]={s:{g:dict(values=np.full(len(TERMINAL_METRICS),i/100+s),
                                pooled=(1.*s,2.*s),beliefs=np.array([.1*s,.2*s]),
                                n_citizens=2,n_positive_evidence=2) for g in GROUPS[c["suite"]]} for s in seeds}
            if c["suite"]=="G":
                calendar[cid]={s:cal.copy() for s in seeds}
                audits[cid]={s:au.copy() for s in seeds}
        with TemporaryDirectory() as td, patch.object(cli,"HORIZON",3), patch.object(cli,"CHECKPOINTS",(0,1,2,3)):
            out=Path(td)
            boot=Bootstrap(len(seeds),draws=40)
            b=cli.terminal_reports(out,term,cells,seeds,effects,boot)
            cli.ecdf_reports(out,b,effects,boot)
            self.assertEqual(cli.feedback_reports(out,calendar,audits,seeds,effects,boot),1)
            write_figures(out,cells)
            df=pd.read_csv(out/"g_audit.csv.gz")
            q=df[(df.estimand=="level")&(df.group=="ordinary")&(df.audit_ordinal==0)]
            self.assertTrue((q[q.metric=="eligible_events"].estimate==0).all())
            self.assertTrue(q[q.metric=="first_substantive_uptake_any"].estimate.isna().all())
            self.assertEqual(len(list(out.glob("*.png"))),8)


if __name__ == "__main__":
    unittest.main()
