"""Synthetic checks of inference, panel alignment, and output formatting."""

import csv
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

import paper_b_sep06 as cli
import repair_paper_b_sep06_calendar as fix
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
        self.assertEqual(len(cm),42)
        self.assertEqual(CALENDAR_METRICS.count("jammer_delivered_any"),1)
        np.testing.assert_equal(cal[0,0,1,cm["jammer_delivered_any"]],[2.,2.])
        np.testing.assert_equal(cal[0,0,0,cm["jammer_delivered_any"]],[0.,0.])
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
            calendar_df=pd.read_csv(out/fix.CALENDAR)
            self.assertEqual(len(calendar_df),22*3*3*4*42)
            ids=[*cli.EFFECT[:-1],"group","target","h_after","metric"]
            self.assertFalse(calendar_df.duplicated(ids).any())
            with gzip.open(out/fix.SEED,"rt") as f:
                self.assertEqual(next(csv.reader(f)),[*fix.KEY,*CALENDAR_METRICS])
            write_figures(out,cells)
            df=pd.read_csv(out/"g_audit.csv.gz")
            q=df[(df.estimand=="level")&(df.group=="ordinary")&(df.audit_ordinal==0)]
            self.assertTrue((q[q.metric=="eligible_events"].estimate==0).all())
            self.assertTrue(q[q.metric=="first_substantive_uptake_any"].estimate.isna().all())
            self.assertEqual(len(list(out.glob("*.png"))),8)


class CalendarRepairTests(unittest.TestCase):
    def test_refuse_duplicate_columns_and_conflicting_or_extra_data(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Duplicate column"):
                with cli.writer(Path(tmp), "bad", ["a", "a"]):
                    self.fail("Writer opened with duplicate columns")
            self.assertFalse(list(Path(tmp).iterdir()))
        header = [*fix.KEY, *fix.LEGACY]
        row = ["cell1", "1", cli.G_GROUPS[0], cli.TARGETS[0], "0"] + [""] * 43
        row[len(fix.KEY) + fix.SECOND] = "0"
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            list(fix.checkpoint_rows(iter([header, row]), ["cell1"], [1]))
        with self.assertRaisesRegex(ValueError, "Extra calendar"):
            list(fix.calendar_rows(iter([list(fix.CSV_HEADER), []]), []))
        effect = cli.g_effects(effect_catalog({c.id: asdict(c) for c in approved_cells()}))[0]
        with self.assertRaisesRegex(ValueError, "Duplicate G"):
            cli.g_effects([effect, effect])
        key = next(fix.calendar_blocks([effect]))
        block = [key + [m] + [""] * len(cli.ESTIMATE) for m in fix.LEGACY]
        with self.assertRaisesRegex(ValueError, "Truncated"):
            list(fix.calendar_rows(iter([list(fix.CSV_HEADER), *block[:-1]]), [effect]))
        block[fix.SECOND][-1] = "False"
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            list(fix.calendar_rows(iter([list(fix.CSV_HEADER), *block]), [effect]))
        block[fix.SECOND][-1] = ""
        block[0][len(key)] = block[1][len(key)]
        with self.assertRaisesRegex(ValueError, "Unexpected calendar key"):
            list(fix.calendar_rows(iter([list(fix.CSV_HEADER), *block]), [effect]))

    @staticmethod
    def make_legacy(src, supp):
        """Recreate the old duplicate layout from a fresh synthetic export."""
        cells = {c.id: asdict(c) for c in approved_cells()}
        seeds = list(range(1, 101))
        with cli.writer(src, "cells", ("cell", *cli.CELL)) as w:
            for cid, c in cells.items():
                cli.row(w, dict(cell=cid, **c))
        cal, au = synthetic_feedback()
        def panel(arr):
            return {cid: dict.fromkeys(seeds, arr) for cid, c in cells.items() if c["suite"] == "G"}
        cli.feedback_reports(src, panel(cal), panel(au), seeds, effect_catalog(cells),
                             Bootstrap(len(seeds), draws=10))
        original = {}
        for name in (fix.SEED, fix.CALENDAR):
            with gzip.open(src / name) as f:
                original[name] = fix.stream_hash(f)
            with gzip.open(src / name, "rt", newline="") as f:
                rows = list(csv.reader(f))
            with gzip.open(src / name, "wt", newline="") as f:
                w = csv.writer(f)
                if name == fix.SEED:
                    for row in rows:
                        row.insert(19, row[35])
                        w.writerow(row)
                else:
                    w.writerow(rows[0])
                    for i in range(1, len(rows), 42):
                        block = rows[i:i+42]
                        block.insert(14, block[30])
                        w.writerows(block)
        with ZipFile(supp / fix.AGG, "w") as z:
            for name in fix.TABLES:
                path = src / (name + ".gz")
                if not path.exists():
                    path.write_bytes(gzip.compress(name.encode()))
                z.writestr(name, gzip.decompress(path.read_bytes()))
        with ZipFile(supp / fix.REVIEW, "w") as z:
            sums = []
            for name in fix.REVIEW_FILES:
                if name.endswith(".gz") and not (src / name).exists():
                    (src / name).write_bytes(gzip.compress(name.encode()))
                data = (src / name).read_bytes() if name.endswith(".gz") else name.encode()
                z.writestr(name, data)
                sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
            sums.append(f"{fix.digest(supp / fix.AGG)}  ../{fix.AGG}\n")
            z.writestr("SHA256SUMS", "".join(sums))
        for i in range(19 - len(list(src.iterdir()))):
            (src / f"unchanged{i}").write_bytes(b"unchanged")
        meta = dict(schema=1, status="PASS", run_count=5800, bootstrap=dict(draws=10000),
                    seed_ids=seeds, files={p.name: fix.record(p) for p in src.iterdir()})
        (src / fix.MARKER).write_text(json.dumps(meta))
        return original

    def test_round_trip_and_atomic_failure(self):
        with TemporaryDirectory() as td, patch.object(cli, "HORIZON", 3), \
             patch.object(fix, "HORIZON", 3), patch.object(cli, "CHECKPOINTS", (0, 1, 3)), \
             patch.object(fix, "CHECKPOINTS", (0, 1, 3)):
            src, out, supp = (Path(td) / k for k in ("old", "new", "archives"))
            src.mkdir()
            supp.mkdir()
            original = self.make_legacy(src, supp)
            old = {p: fix.digest(p) for folder in (src, supp) for p in folder.iterdir()}
            fix.repair(src, out, supp)
            for p, checksum in old.items():
                self.assertEqual(fix.digest(p), checksum)
            for name, checksum in original.items():
                with gzip.open(out / name) as f:
                    self.assertEqual(fix.stream_hash(f), checksum)
            receipt = fix.read(out / fix.MARKER)
            self.assertEqual(receipt["calendar_repair"]["removed_rows"], (15*4 + 7*3)*9)
            self.assertEqual(receipt["calendar_repair"]["checkpoint_rows"], 27000)
            for name, info in receipt["files"].items():
                self.assertEqual(fix.record(out / name), info)
            self.assertEqual(fix.review_payload(out / "submission"), fix.review_payload(supp))
            with self.assertRaisesRegex(ValueError, "already exists"):
                fix.repair(src, out)
            with ZipFile(supp / fix.REVIEW, "w") as z:
                z.writestr("unexpected", "file")
            failed = out.with_name("failed")
            with self.assertRaisesRegex(ValueError, "Unexpected review"):
                fix.repair(src, failed, supp)
            self.assertFalse(failed.exists())
            self.assertFalse(list(Path(td).glob(".calendar-*")))
            with (src / fix.CALENDAR).open("ab") as f:
                f.write(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Input mismatch"):
                fix.repair(src, failed)
            self.assertFalse(failed.exists())


if __name__ == "__main__":
    unittest.main()
