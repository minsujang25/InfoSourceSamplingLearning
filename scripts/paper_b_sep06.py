"""Run SEP-06 on completed Paper B extension outputs (read-only input)."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
import csv
import gzip
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from sep06.feedback import (AUDIT_COUNT, AUDIT_METRICS, CALENDAR_COUNTS, CALENDAR_METRICS,
                            G_GROUPS, HORIZON, TARGETS, run_feedback)
from sep06.statistics import (BOOTSTRAP_SEED, DRAWS, GROUPS, TERMINAL_METRICS, Bootstrap,
                              cell_id, divide, ecdf_grid, effect_catalog, exact_ecdf,
                              grid_ecdf, paired, terminal_metrics)


CHECKPOINTS=(0,1,2,3,6,11,26,51,100,200,400)
ESTIMATE=("estimate","ci_low","ci_high","n_expected","n_valid","n_missing","n_boot_valid",
          "n_observed_pairs","ci_requested")
EFFECT=("section","estimand","suite","policy","axis","axis_value","terms")
CELL=("suite","level","policy","block","h","prior_shift","jammer_mean","epsilon","archive_variant")
EXPECTED_BLOCKS=dict(focal_replay=1200,epsilon_replay=200,random_controls=800,sweep_h=600,
                     sweep_m=1200,sweep_mu=1200,sweep_epsilon=600)


def require(ok,message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load_plan(root):
    ready=read(root/"readiness.json")
    plan=read(root/"run_plan.json")
    plan_hash=digest(root/"run_plan.json")
    require(plan["schema"]==1 and ready["status"]=="READY" and
            plan_hash==ready["run_plan_sha256"] and plan["identity"]==ready["identity"],
            "Run plan differs from the approved readiness fingerprint")
    identity=plan["identity"]
    for name,n in (("replay",1400),("controls",800),("sweeps",3600)):
        m=read(root/"production"/(name+".complete.json"))
        require((m["status"],m["executions"],m["identity"])==("PASS",n,identity),
                f"Invalid completion marker for {name}")
    runs=plan["runs"]
    config={}
    cohorts=defaultdict(set)
    keys=set()
    for r in runs:
        cid=cell_id(r)
        require(r["key"]==f"{r['seed']}__{cid}" and r["seed"] not in cohorts[cid] and r["key"] not in keys,
                f"Invalid or duplicate key {r['key']}")
        require(config.setdefault(cid,r["config"])==r["config"],f"Inconsistent cell {cid}")
        cohorts[cid].add(r["seed"])
        keys.add(r["key"])
    actual={p.name for p in (root/"production").iterdir() if p.is_dir() and not p.name.startswith(".")}
    require(actual==keys,"Production run-key inventory differs from the approved plan")
    require(len(cohorts)==58 and len(keys)==5800 and Counter(r["config"]["block"] for r in runs)==EXPECTED_BLOCKS,
            "Unexpected scientific inventory")
    seeds=sorted(next(iter(cohorts.values())))
    require(len(seeds)==100 and all(a==set(seeds) for a in cohorts.values()),"Unmatched seed cohort")
    expected_replays=sum(r["archive_key"] is not None for r in runs)
    expected_focal=sum(r["full_history"] for r in runs)
    expected_g=sum(r["full_history"] and r["config"]["suite"]=="G" for r in runs)
    require((expected_replays,expected_focal,expected_g)==(1400,2000,1000),"Unexpected replay/history coverage")
    return runs,config,seeds,identity,plan_hash


@contextmanager
def writer(folder,name,fields):
    fields=tuple(fields)
    require(len(fields)==len(set(fields)),f"Duplicate column in {name}")
    with gzip.open(folder/f"{name}.csv.gz","wt",encoding="utf-8",newline="",compresslevel=4) as f:
        out=csv.DictWriter(f,list(fields))
        out.writeheader()
        yield out


def clean(v):
    if isinstance(v,np.generic):
        v=v.item()
    return "" if v is None or (isinstance(v,float) and not math.isfinite(v)) else v


def row(w,fields):
    w.writerow({k:clean(v) for k,v in fields.items()})


def scalar_rows(stats,labels,prefix,n):
    for i,label in enumerate(labels):
        yield {**prefix,**label,"n_expected":n,
               **{k:stats[k][i] for k in stats}}


def read_run(job):
    root,identity,r=job
    key=r["key"]
    folder=root/"production"/key
    receipt=read(folder/"manifest.json")
    require((receipt["key"],receipt["run"],receipt["identity"])==(key,r,identity),
            f"Stored run provenance mismatch: {key}")
    g_full=r["full_history"] and r["config"]["suite"]=="G"
    dependencies=["states.json.gz"]
    if g_full:
        dependencies.extend(("citizen.csv.gz","source.csv.gz","audit.csv.gz"))
    hashes={}
    for name in dependencies:
        file=folder/name
        record=receipt["files"][name]
        require(file.is_file() and not file.is_symlink() and file.stat().st_size==record["bytes"]
                and digest(file)==record["sha256"],f"Input file differs: {key}/{name}")
        hashes[name]=record["sha256"]
    with gzip.open(folder/"states.json.gz","rt") as f:
        data=json.load(f)
    require(len(data["terminal"])==100 and data["validation"]==receipt["diagnostics"],
            f"Invalid terminal payload: {key}")
    term=terminal_metrics(data,r["config"])
    return term,run_feedback(folder,data) if g_full else None,hashes


def collect(root,folder,runs,identity,workers):
    term,calendar,audits=defaultdict(dict),defaultdict(dict),defaultdict(dict)
    start=time.monotonic()
    with gzip.open(folder/"inputs.jsonl.gz","wt",encoding="utf-8") as sources:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
            completed=0
            # Bound queued result payloads from the source/citizen panels.
            for i in range(0,len(runs),workers*4):
                batch=runs[i:i+workers*4]
                outcomes=pool.map(read_run,((root,identity,r) for r in batch),chunksize=1)
                for r,(values,feedback,hashes) in zip(batch,outcomes):
                    cid,seed=cell_id(r),r["seed"]
                    term[cid][seed]=values
                    if feedback is not None:
                        calendar[cid][seed],audits[cid][seed]=feedback
                    sources.write(json.dumps(dict(key=r["key"],files=hashes),sort_keys=True)+"\n")
                    completed+=1
                    if completed%100==0 or completed==len(runs):
                        seconds=time.monotonic()-start
                        print(f"Read {completed:,}/{len(runs):,} runs ({seconds:.0f}s)",flush=True)
    require(len(term)==58 and len(calendar)==len(audits)==10,"Analysis input coverage differs")
    return term,calendar,audits


def terminal_reports(folder,term,cells,seeds,effects,boot):
    with writer(folder,"terminal_seed",("seed","cell","group","n_citizens","n_positive_evidence",
                 "Q_D_sum","Q_all_sum",*TERMINAL_METRICS)) as w:
        for cid,config in sorted(cells.items()):
            groups=GROUPS[config["suite"]]
            for seed in seeds:
                for group in groups:
                    data=term[cid][seed][group]
                    row(w,dict(seed=seed,cell=cid,group=group,n_citizens=data["n_citizens"],
                            n_positive_evidence=data["n_positive_evidence"],
                            Q_D_sum=data["pooled"][0],Q_all_sum=data["pooled"][1],
                            **dict(zip(TERMINAL_METRICS,data["values"]))))
    cells_data={(cid,g):[term[cid][seed][g] for seed in seeds]
                for cid,c in cells.items() for g in GROUPS[c["suite"]]}
    values={k:np.asarray([d["values"] for d in rows]) for k,rows in cells_data.items()}
    pooled={k:np.asarray([d["pooled"] for d in rows]) for k,rows in cells_data.items()}
    beliefs={k:[d["beliefs"] for d in rows] for k,rows in cells_data.items()}
    labels=[dict(metric=m) for m in TERMINAL_METRICS]
    with ExitStack() as stack:
        fields=(*EFFECT,"group","metric","weighting",*ESTIMATE)
        main=stack.enter_context(writer(folder,"terminal_estimates",fields))
        threshold=stack.enter_context(writer(folder,"threshold_estimates",fields))
        for e in effects:
            for g in GROUPS[e.suite]:
                prefix={**e.label(),"group":g}
                stats=boot.means(paired([(sign,values[cid,g]) for sign,cid in e.terms]))
                for result in scalar_rows(stats,labels,{**prefix,"weighting":"equal_seed"},len(seeds)):
                    m=result["metric"]
                    if m.startswith("jammer_side_relative") and result["n_valid"]==0:
                        continue  # relative thresholds apply to the location sweep and its anchors
                    if m=="realized_same_group_peer_share" and e.suite=="G":
                        continue
                    dest=threshold if m.startswith(("near_truth_","jammer_side_")) or m.endswith("_primary") else main
                    row(dest,result)
                stats=boot.pooled([(sign,pooled[cid,g][:,0],pooled[cid,g][:,1]) for sign,cid in e.terms])
                for result in scalar_rows(stats,[dict(metric="W_D_pooled")],
                                          {**prefix,"weighting":"pooled_precision"},len(seeds)):
                    row(main,result)
    return beliefs


def ecdf_reports(folder,beliefs,effects,boot):
    grid=ecdf_grid((row for data in beliefs.values() for row in data))
    grid_values={k:grid_ecdf(rows,grid) for k,rows in beliefs.items()}
    with writer(folder,"ecdf_exact_levels",("cell","group","x","cdf","n_seeds")) as out:
        for (cid,g),rows in sorted(beliefs.items()):
            knots,cdf=exact_ecdf(rows)
            for x,y in zip(knots,cdf):
                row(out,dict(cell=cid,group=g,x=x,cdf=y,n_seeds=boot.n))
    labels=[dict(x=x) for x in grid]
    with writer(folder,"ecdf_common_grid",(*EFFECT,"group","x",*ESTIMATE)) as out:
        for e in effects:
            for g in GROUPS[e.suite]:
                stats=boot.means(paired([(sign,grid_values[cid,g]) for sign,cid in e.terms]))
                for result in scalar_rows(stats,labels,{**e.label(),"group":g},boot.n):
                    row(out,result)
    return len(grid)


def g_effects(effects):
    effects=[e for e in effects if e.suite=="G"]
    keys={(e.section,e.name,e.suite,e.policy,e.axis,e.axis_value) for e in effects}
    require(len(keys)==len(effects), "Duplicate G feedback contrast")
    return effects


def feedback_reports(folder,calendar,audits,seeds,effects,boot):
    effects=g_effects(effects)
    require(len(CALENDAR_METRICS)==len(set(CALENDAR_METRICS)), "Duplicate G calendar metric")
    require(len(CHECKPOINTS)==len(set(CHECKPOINTS)), "Duplicate G calendar checkpoint")
    horizon=HORIZON
    last_ordinal=max(a.shape[1] for by_seed in audits.values() for a in by_seed.values())-1
    audit_data={}
    for cid in tuple(audits):
        by_seed=audits.pop(cid)
        a=np.zeros((len(seeds),len(G_GROUPS),last_ordinal+1,len(AUDIT_METRICS),2))
        for m in AUDIT_COUNT:
            a[:,:,:,AUDIT_METRICS.index(m),1]=1.
        for j,seed in enumerate(seeds):
            sample=by_seed[seed]
            a[j,:,:sample.shape[1]]=sample
        audit_data[cid]=a
    cal_data={}
    for cid in tuple(calendar):
        by_seed=calendar.pop(cid)
        cal_data[cid]=np.stack([by_seed[seed] for seed in seeds])
    with writer(folder,"g_calendar_seed_checkpoints",
                ("cell","seed","group","target","h_after",*CALENDAR_METRICS)) as w:
        for cid,a in sorted(cal_data.items()):
            for ig,g in enumerate(G_GROUPS):
                for it,when in enumerate(TARGETS):
                    for h in CHECKPOINTS:
                        ratios=divide(a[:,ig,it,h,:,0],a[:,ig,it,h,:,1])
                        for j,seed in enumerate(seeds):
                            row(w,dict(cell=cid,seed=seed,group=g,target=when,h_after=h,
                                       **dict(zip(CALENDAR_METRICS,ratios[j]))))
    with writer(folder,"g_audit_seed",
                ("cell","seed","group","audit_ordinal","expected_requests_sum","request_opportunities",*AUDIT_METRICS)) as w:
        px=AUDIT_METRICS.index("expected_probability_at_risk_pooled")
        for cid,a in sorted(audit_data.items()):
            for ig,g in enumerate(G_GROUPS):
                for ordinal in range(last_ordinal+1):
                    ac=a[:,ig,ordinal]
                    ratios=divide(ac[:,:,0],ac[:,:,1])
                    for j,seed in enumerate(seeds):
                        row(w,dict(cell=cid,seed=seed,group=g,audit_ordinal=ordinal,
                                expected_requests_sum=ac[j,px,0],request_opportunities=ac[j,px,1],
                                **dict(zip(AUDIT_METRICS,ratios[j]))))
    with writer(folder,"g_calendar",
                (*EFFECT,"group","target","period","h_before","h_after","metric",*ESTIMATE)) as out:
        for number,e in enumerate(effects,1):
            hours=CHECKPOINTS if e.name=="policy_interaction" else tuple(range(horizon+1))
            hix=np.asarray(hours,dtype=int)
            labels=[dict(period=h-1 if h else None,h_before=h-1 if h else None,h_after=h,metric=m)
                    for h in hours for m in CALENDAR_METRICS]
            ci=[x["h_after"] in CHECKPOINTS for x in labels]
            for ig,g in enumerate(G_GROUPS):
                for it,when in enumerate(TARGETS):
                    terms=[]
                    for sign,cid in e.terms:
                        a=cal_data[cid][:,ig,it,hix,:,:]
                        terms.append((sign,divide(a[...,0],a[...,1])))
                    stats=boot.means(paired(terms),with_ci=ci)
                    for result in scalar_rows(stats,labels,{**e.label(),"group":g,"target":when},boot.n):
                        row(out,result)
            if number%5==0 or number==len(effects):
                print(f"G calendar estimates {number}/{len(effects)} contrasts and levels",flush=True)
    with writer(folder,"g_audit",
                (*EFFECT,"group","audit_ordinal","metric","weighting",*ESTIMATE)) as out:
        labels=[dict(audit_ordinal=j,metric=m) for j in range(last_ordinal+1)
                for m in AUDIT_METRICS if m!="expected_probability_at_risk_pooled"]
        pooled_labels=[dict(audit_ordinal=j,metric="expected_probability_at_risk_pooled") for j in range(last_ordinal+1)]
        for e in effects:
            for ig,g in enumerate(G_GROUPS):
                terms=[(w,audit_data[cid][:,ig]) for w,cid in e.terms]
                stat=boot.means(paired([(w,divide(a[:,:,:-1,0],a[:,:,:-1,1])) for w,a in terms]))
                for result in scalar_rows(stat,labels,{**e.label(),"group":g,"weighting":"equal_seed"},boot.n):
                    row(out,result)
                stat=boot.pooled([(w,a[:,:,-1,0],a[:,:,-1,1]) for w,a in terms])
                for result in scalar_rows(stat,pooled_labels,{**e.label(),"group":g,"weighting":"pooled_risk_periods"},boot.n):
                    row(out,result)
    return last_ordinal


def analyze(root,out,workers):
    runs,cells,seeds,identity,plan_hash=load_plan(root)
    require(out!=root and not out.is_relative_to(root/"production"),
            "Choose a separate analysis output directory")
    require(not out.exists(),"Analysis output already exists; use a fresh output directory")
    out.parent.mkdir(parents=True,exist_ok=True)
    draft=Path(tempfile.mkdtemp(prefix=f".{out.name}.partial-",dir=out.parent))
    print(f"Staging analysis output in {draft}",flush=True)
    with writer(draft,"cells",("cell",*CELL)) as w:
        for cid,c in sorted(cells.items()):
            row(w,dict(cell=cid,**c))
    term,calendar,audits=collect(root,draft,runs,identity,workers)
    boot=Bootstrap(len(seeds))
    effects=effect_catalog(cells)
    print("Writing seed-paired terminal and threshold estimates",flush=True)
    beliefs=terminal_reports(draft,term,cells,seeds,effects,boot)
    print("Writing exact level ECDFs and paired common-grid ECDF estimates",flush=True)
    ecdf_points=ecdf_reports(draft,beliefs,effects,boot)
    print("Writing G calendar and completed-audit ordinal summaries",flush=True)
    last_ordinal=feedback_reports(draft,calendar,audits,seeds,effects,boot)
    from sep06.plots import write_figures
    write_figures(draft,cells)
    repo=Path(__file__).resolve().parents[1]
    revision=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    code={str(p.relative_to(repo)):digest(p)
          for p in [Path(__file__).resolve(),*sorted((repo/"scripts"/"sep06").glob("*.py"))]}
    metadata=dict(schema=1,status="PASS",cohort="Study 2",production_sha=identity["commit"],
                  run_plan_sha256=plan_hash,analysis_commit=revision,analysis_source_sha256=code,
                  run_count=5800,replay_count=1400,new_count=4400,seed_ids=seeds,
                  bootstrap=dict(draws=DRAWS,rng_seed=BOOTSTRAP_SEED,unit="paired whole seed",
                                 rng="numpy.default_rng",interval="pointwise percentile 2.5%,97.5%"),
                  ecdf_common_points=ecdf_points,highest_audit_ordinal=last_ordinal,
                  estimands={
                    "W_D_citizen_mean":"Mean native individual share; zero when assigned total precision is zero.",
                    "W_D_pooled":"Sum Jammer precision / sum assigned precision; denominators rebuilt within each draw.",
                    "n_valid":"Finite matched seed rows; for pooled ratios, seed rows with positive exposure in all arms.",
                    "n_observed_pairs":"Pooled ratio source rows present in all arms, including zero exposure.",
                    "primary_threshold_partition":"near: |mu|<=0.5; positive intermediate: 0.5<mu<=2; Jammer-side: mu>2; opposite tail: mu<−0.5.",
                    "relative_threshold":"mu>fraction*mu_D; separate from the fixed thresholds. Sensitivity definitions can overlap, such as mu>0.75 and |mu|<=1.",
                    "ecdf":"Equal seed weight; exact level knots and common-grid intervals; estimate contrasts pointwise.",
                    "calendar":"period t maps to pre index h=t and post index h=t+1; h=0 initial state. CI at fixed checkpoints.",
                    "relative_score":"Absolute Jammer displacement minus minimum absolute displacement of other eligible sources.",
                    "source_gap":"Receiver minus source position; mean over available opportunities. Absolute gaps also reported.",
                    "audit_risk":"First following substantive period before next audit or horizon; undefined if no eligible period.",
                    "audit_ordinal":"Completed-audit ordinal starting at 0; counts explicitly zero where no event is observed.",
                    "interpretation":"Trajectory-conditioned model comparisons; no causal mediation estimand.",
                  })
    metadata["files"]={p.name:dict(bytes=p.stat().st_size,sha256=digest(p))
                       for p in sorted(draft.iterdir()) if p.is_file()}
    (draft/"analysis.complete.json").write_text(json.dumps(metadata,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    require(not out.exists(),"Analysis output appeared during execution")
    draft.rename(out)
    print(f"PASS | analysis outputs saved to {out}",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",required=True,type=Path,help="SEP root with run_plan.json and production/")
    ap.add_argument("--output",required=True,type=Path,help="New directory for analysis outputs")
    ap.add_argument("--workers",type=int,default=8)
    a=ap.parse_args()
    require(a.workers>0,"Workers must be positive")
    require(Path(sys.prefix).name=="paper-b","Use the existing paper-b environment")
    analyze(a.input.resolve(),a.output.resolve(),a.workers)


if __name__=="__main__":
    main()
