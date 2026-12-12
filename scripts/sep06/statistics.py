"""Whole-seed estimands. Arrays always have the matched seed as the first axis."""

from dataclasses import dataclass
from itertools import product
import json
import math
import warnings

import numpy as np


POLICIES = ("adaptive", "frozen", "neutral", "random_adaptive", "random_frozen")
GROUPS = {"H": ("population", "assigned_plus", "assigned_minus"),
          "G": ("population", "gateway", "ordinary")}
ORIGINS = ("prior", "expert_direct", "expert_relayed", "jammer_direct", "jammer_relayed")
ACCOUNT = tuple(f"{prefix}_{origin}" for prefix in ("c", "z") for origin in ORIGINS)
NEAR = (.25, .50, 1.)
FIXED = (1.5, 2., 2.5)
RELATIVE = (.375, .50, .625)
TERMINAL_METRICS = (
    "mse", "mean_belief", "subjective_sd", "Q_D", "W_D_citizen_mean",
    "d", "r", "gamma_D", "innovation", *ACCOUNT,
    *(f"near_truth_{x:.2f}" for x in NEAR),
    *(f"jammer_side_fixed_{x:.2f}" for x in FIXED),
    *(f"jammer_side_relative_{x:.3f}" for x in RELATIVE),
    "intermediate_primary", "opposite_tail_primary",
    "evidence_share_denominator_positive", "realized_same_group_peer_share",
)
BOOTSTRAP_SEED = 20261212
DRAWS = 10000


def divide(a, b):
    numerator, denominator = np.broadcast_arrays(a, b)
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan),
                     where=denominator > 0)


class Bootstrap:
    def __init__(self, n, draws=DRAWS, rng_seed=BOOTSTRAP_SEED):
        self.n = n
        self.draws = draws
        picks = np.random.default_rng(rng_seed).integers(n, size=(draws, n))
        self.weights = np.bincount((np.arange(draws)[:, None] * n + picks).ravel(),
                                   minlength=draws*n).reshape(draws, n).astype(float)

    def _summaries(self, value, n_valid, selected, draw_values):
        lower = np.full(value.shape, np.nan)
        upper = np.full(value.shape, np.nan)
        n_draws = np.zeros(value.shape, dtype=int)
        where = np.flatnonzero(selected & (n_valid > 0))
        for start in range(0, len(where), 128):
            cols = where[start:start+128]
            x = draw_values(cols)
            n_draws[cols] = np.count_nonzero(np.isfinite(x), axis=0)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
                lower[cols], upper[cols] = np.nanquantile(x, [.025, .975], axis=0)
        return dict(estimate=value, ci_low=lower, ci_high=upper,
                    n_valid=n_valid, n_missing=self.n-n_valid, n_boot_valid=n_draws,
                    ci_requested=selected)

    def means(self, values, with_ci=None):
        x = np.asarray(values, dtype=float).reshape(self.n, -1)
        good = np.isfinite(x)
        y = np.where(good, x, 0.)
        den = good.sum(axis=0)
        take = np.ones(y.shape[1], dtype=bool) if with_ci is None else np.asarray(with_ci, bool)
        complete = bool(good.all())

        def draws(cols):
            denominator = self.n if complete else self.weights @ good[:, cols].astype(float)
            return divide(self.weights @ y[:, cols], denominator)

        return self._summaries(divide(y.sum(axis=0), den), den, take, draws)

    def pooled(self, terms, with_ci=None):
        """Sum coefficients times ratios of sums, using common paired seed draws."""
        a = [(w, np.asarray(num).reshape(self.n, -1), np.asarray(den).reshape(self.n, -1))
             for w,num,den in terms]
        # Each arm contributes its own numerator and denominator. Zero exposure
        # contributes no exposure to a pooled estimand and defines no seed-level ratio.
        common = np.logical_and.reduce([np.isfinite(x) & np.isfinite(y) & (y >= 0)
                                        for _,x,y in a])
        effective = common & np.logical_and.reduce([y > 0 for _,_,y in a])
        a = [(w,np.where(common,x,0.),np.where(common,y,0.)) for w,x,y in a]
        n_valid = effective.sum(axis=0)
        estimate = sum(w*divide(x.sum(axis=0),y.sum(axis=0)) for w,x,y in a)
        take = np.ones(len(estimate),dtype=bool) if with_ci is None else np.asarray(with_ci,bool)

        def draws(cols):
            return sum(w*divide(self.weights@x[:,cols],self.weights@y[:,cols]) for w,x,y in a)

        # Pooling can define a ratio in both arms even when their positive-exposure
        # seed sets do not intersect. Use the estimate mask for whether to compute CI.
        defined = np.isfinite(estimate)
        out = self._summaries(estimate, np.where(defined, np.maximum(n_valid,1),n_valid),
                              take, draws)
        out["n_valid"] = n_valid
        out["n_missing"] = self.n-n_valid
        out["n_observed_pairs"] = common.sum(axis=0)
        return out


def paired(terms):
    """Finite only where all contributing values for that seed and metric exist."""
    return sum(w*x for w,x in terms)


def json_terms(terms):
    return json.dumps([[weight,cell] for weight,cell in terms], separators=(",",":"))


@dataclass(frozen=True)
class Effect:
    section: str
    name: str
    suite: str
    policy: str
    axis: str
    axis_value: float | str
    terms: tuple

    def label(self):
        return dict(section=self.section,estimand=self.name,suite=self.suite,policy=self.policy,
                    axis=self.axis,axis_value=self.axis_value,terms=json_terms(self.terms))


def cell_id(run):
    return run["key"].split("__",1)[1]


def effect_catalog(cells):
    """Look up existing focal and epsilon anchors by the full actual configuration."""
    lookup={}
    for cid,c in cells.items():
        key=(c["suite"],c["level"] if c["suite"]=="G" else c["h"],c["policy"],
             c["prior_shift"],c["jammer_mean"],c["epsilon"])
        if key in lookup:
            raise ValueError(f"Duplicate scientific cell: {key}")
        lookup[key]=cid

    def find(suite,level,policy,m=3,d=4,e=.05):
        return lookup[suite,level,policy,m,d,e]

    out=[]
    for cid,c in sorted(cells.items()):
        section="focal" if c["block"] in ("focal_replay","random_controls") else "sweep"
        out.append(Effect(section,"level",c["suite"],c["policy"],"cell",cid,((1,cid),)))
    interactions=(
        ("adaptive_minus_random_adaptive", ((1,"adaptive"),(-1,"random_adaptive"))),
        ("frozen_minus_random_frozen", ((1,"frozen"),(-1,"random_frozen"))),
        ("random_adaptive_minus_random_frozen", ((1,"random_adaptive"),(-1,"random_frozen"))),
        ("random_adaptive_minus_neutral", ((1,"random_adaptive"),(-1,"neutral"))),
        ("random_frozen_minus_neutral", ((1,"random_frozen"),(-1,"neutral"))),
        ("J", ((1,"adaptive"),(-1,"frozen"),(-1,"random_adaptive"),(1,"random_frozen"))),
        ("adaptive_minus_frozen", ((1,"adaptive"),(-1,"frozen"))),
    )
    for suite in ("H","G"):
        low,high=(.50,.90) if suite=="H" else ("low","high")
        deltas={p:((1,find(suite,high,p)),(-1,find(suite,low,p))) for p in POLICIES}
        for p,t in deltas.items():
            out.append(Effect("focal","high_minus_low",suite,p,"structure","high-low",t))
        for name,t in interactions:
            if name=="adaptive_minus_frozen" and suite!="G":
                continue
            out.append(Effect("focal","policy_interaction",suite,name,"structure","high-low",
                              tuple((sign*w,cid) for sign,p in t for w,cid in deltas[p])))

    for p in ("adaptive","neutral"):
        for h in (.50,.60,.70,.80,.90):
            t=((1,find("H",h,p)),(-1,find("H",.50,p)))
            out.append(Effect("sweep","minus_h050","H",p,"h",h,t))
        for axis,values in (("m",(0,1,2,3)),("mu_D",(2,4,6,8)),
                            ("epsilon",(.05,.10,.20,.35,.50))):
            if axis=="epsilon" and p=="neutral":
                continue
            for x in values:
                kw={dict(m="m",mu_D="d",epsilon="e")[axis]:x}
                t=((1,find("H",.90,p,**kw)),(-1,find("H",.50,p,**kw)))
                out.append(Effect("sweep","high_minus_low","H",p,axis,x,t))
    return out


def terminal_metrics(states, config):
    citizens=states["terminal"]
    suite=config["suite"]
    mu_d=config["jammer_mean"]
    people={r["citizen"]:r for r in citizens}
    if len(people)!=len(citizens) or not people:
        raise ValueError("Missing or duplicate terminal citizens")
    slots=states["topology_slots"]
    groups={i:r["group"] for i,r in people.items()}
    group_keys=GROUPS[suite]
    data={}
    for group in group_keys:
        if group=="population":
            pop=citizens
        elif suite=="H":
            pop=[r for r in citizens if r["group"]==(1 if group=="assigned_plus" else -1)]
        else:
            pop=[r for r in citizens if r["role"]==group]
        if not pop:
            raise ValueError(f"Empty approved terminal subgroup: {group}")
        mu=np.asarray([r["mu"] for r in pop],dtype=float)
        if not np.isfinite(mu).all() or not all(math.isfinite(x["sd"]) and x["sd"]>0 for x in pop):
            raise ValueError("Invalid terminal beliefs")
        qs=np.asarray([sum(r["Q_immediate"]["Q_"+k] for k in
                           ("expert","jammer","same_peer","other_peer")) for r in pop])
        qd=np.asarray([r["Q_immediate"]["Q_jammer"] for r in pop])
        w=np.asarray([r["W_jammer"] for r in pop])
        if (qs<0).any() or (qd<0).any() or not np.isfinite(w).all():
            raise ValueError("Invalid native precision accounting")
        np.testing.assert_allclose(w,np.divide(qd,qs,out=np.zeros_like(qd),where=qs>0),rtol=1e-12,atol=1e-12)
        near=np.abs(mu)<=.50
        side=mu>2.
        s=dict(mse=np.mean(mu**2),mean_belief=np.mean(mu),
               subjective_sd=np.mean([v["sd"] for v in pop]),
               Q_D=np.mean(qd),W_D_citizen_mean=np.mean(w),
               d=np.mean([v["c_jammer_direct"] for v in pop]),
               r=np.mean([v["c_jammer_relayed"] for v in pop]),
               gamma_D=np.mean([v["gamma"] for v in pop]),
               intermediate_primary=np.mean((mu>.50)&(mu<=2.)),
               opposite_tail_primary=np.mean(mu<-.50),
               evidence_share_denominator_positive=np.mean(qs>0),
               **{k:np.mean([v[k] for v in pop]) for k in ("innovation",*ACCOUNT)})
        s.update({f"near_truth_{x:.2f}":np.mean(np.abs(mu)<=x) for x in NEAR})
        s.update({f"jammer_side_fixed_{x:.2f}":np.mean(mu>x) for x in FIXED})
        relative=suite=="H" and config["policy"] in ("adaptive","neutral") and config["h"] in (.50,.90) and config["prior_shift"]==3 and config["epsilon"]==.05
        s.update({f"jammer_side_relative_{x:.3f}":np.mean(mu>x*mu_d) if relative else np.nan for x in RELATIVE})
        if suite=="H":
            same=[]
            for r in pop:
                i=r["citizen"]
                same.extend(groups[j]==groups[i] for j in slots[str(i)] if j in groups)
            s["realized_same_group_peer_share"]=sum(same)/len(same)
        else:
            s["realized_same_group_peer_share"]=np.nan
        data[group]=dict(values=np.asarray([s[k] for k in TERMINAL_METRICS]),
                         pooled=(float(qd.sum()),float(qs.sum())), beliefs=np.sort(mu),
                         n_citizens=len(mu), n_positive_evidence=int(np.sum(qs>0)))
    return data


def ecdf_grid(beliefs):
    beliefs=list(beliefs)
    lo=min(float(np.min(x)) for x in beliefs)
    hi=max(float(np.max(x)) for x in beliefs)
    cutoffs={*FIXED,*NEAR,*(-x for x in NEAR)}
    cutoffs.update(d*x for d,x in product((2,4,6,8),RELATIVE))
    low=math.floor(20*min(lo,min(cutoffs)))-1
    high=math.ceil(20*max(hi,max(cutoffs)))+1
    return np.unique([*(np.arange(low,high+1)/20.),*cutoffs])


def exact_ecdf(sorted_rows):
    xs=np.concatenate(sorted_rows)
    weight=np.concatenate([np.full(len(row),1/(len(sorted_rows)*len(row))) for row in sorted_rows])
    order=np.argsort(xs)
    unique, starts=np.unique(xs[order],return_index=True)
    cumulative=np.cumsum(np.add.reduceat(weight[order],starts))
    cumulative[-1]=1.
    return unique,cumulative


def grid_ecdf(rows,grid):
    return np.asarray([np.searchsorted(row,grid,side="right")/len(row) for row in rows])
