"""G feedback summaries derived from observed source, citizen, and audit records."""

import numpy as np
import pandas as pd

from .statistics import GROUPS


G_GROUPS = GROUPS["G"]
TARGETS = ("all","audit","substantive")
CLASSES = ("expert","jammer","gateway_peer","non_gateway_peer")
HORIZON = 400
AUDIT_COUNT = ("audit_events","eligible_events","no_eligible_events","horizon_closed_events",
               "censored_by_next_audit","censored_at_horizon",
               "eligible_substantive_periods")
AUDIT_METRICS = (
    *AUDIT_COUNT,"audit_period","jammer_score_pre","jammer_score_post","jammer_score_change",
    "relative_score_pre","relative_score_post","relative_score_change",
    "latent_rank_one_pre","latent_rank_one_post","latent_rank_one_change",
    "behavior_rank_one_pre","behavior_rank_one_post","behavior_rank_one_change",
    "next_substantive_expected_probability","first_substantive_request_share",
    "first_substantive_uptake_any","expected_probability_at_risk_pooled",
)
BASE_CALENDAR = (
    "citizen_periods","mu_pre","mu_post","sd_pre","sd_post","q_D","Q_D",
    "d","r","gamma_D","jammer_expected_probability","jammer_sampling_probability",
    "jammer_realized_request_share","jammer_delivery_share",
    "jammer_latent_rank_one_pre","jammer_latent_rank_one_post",
    "jammer_behavior_rank_one_pre","jammer_behavior_rank_one_post",
    "jammer_score_pre","jammer_score_post","jammer_relative_score_pre","jammer_relative_score_post",
)
OPPORTUNITY = ("available","signed_gap","absolute_gap","delivered_any","assigned_precision")
# Exactly one Jammer opportunity per citizen-period. Its delivered_any flag
# comes from the class loop below, just like the other source classes.
CALENDAR_METRICS = BASE_CALENDAR + tuple(f"{s}_{m}" for s in CLASSES for m in OPPORTUNITY)
if len(set(CALENDAR_METRICS)) != len(CALENDAR_METRICS):
    raise ValueError("Duplicate G calendar metric")
CALENDAR_COUNTS = ("citizen_periods",*(f"{s}_available" for s in CLASSES))


def read_columns(folder,name,fields):
    return pd.read_csv(folder/f"{name}.csv.gz",usecols=list(fields),float_precision="round_trip")


def ratio_pair(values):
    values=np.asarray(values,dtype=float)
    finite=np.isfinite(values)
    return np.where(finite,values,0.),finite.astype(float)


def rank_one(values):
    values=np.asarray(values,dtype=float)
    return np.where(np.isfinite(values), (values==1).astype(float), np.nan)


def aggregate(record,index,mask,count,cols,total_metrics):
    """Bins of per-observation (numerator, denominator); absent values stay undefined."""
    result=np.zeros((count,len(total_metrics),2))
    bins=index[mask]
    for j,m in enumerate(total_metrics):
        if m in cols:
            result[:,j,0]=np.bincount(bins,minlength=count,weights=cols[m][0][mask])
            result[:,j,1]=1.
        elif m in record:
            num,den=record[m]
            result[:,j,0]=np.bincount(bins,minlength=count,weights=num[mask])
            result[:,j,1]=np.bincount(bins,minlength=count,weights=den[mask])
    return result


def indexes(people,periods,n,first):
    positions=np.asarray(people,int)-first
    t=np.asarray(periods,int)
    if (positions<0).any() or (positions>=n).any() or (t<0).any():
        raise ValueError("Invalid citizen-period key")
    return t*n+positions


def calendar_arrays(citizen,source,terminal,initial,horizon):
    n=len(terminal)
    first=min(terminal)
    roles=np.asarray([terminal[i]["role"] for i in range(first,first+n)])
    cidx=indexes(citizen.citizen,citizen.period,n,first)
    if len(cidx)!=n*horizon or not np.array_equal(np.sort(cidx),np.arange(n*horizon)):
        raise ValueError("Valid citizen-period panel required")
    c=citizen.iloc[np.argsort(cidx)]
    sidx=indexes(source.citizen,source.period,n,first)
    if (sidx>=n*horizon).any() or source.duplicated(["citizen","period","source"]).any():
        raise ValueError("Invalid source/citizen-period key")
    jammer=source.source_class=="jammer"
    if not np.array_equal(np.sort(sidx[jammer]),np.arange(n*horizon)):
        raise ValueError("Missing or duplicate Jammer opportunity")
    d=source.loc[jammer].iloc[np.argsort(sidx[jammer])]
    others=~jammer
    relative=[]
    for moment in ("pre","post"):
        best=np.full(n*horizon,np.inf)
        np.minimum.at(best,sidx[others],source.loc[others,"score_"+moment].to_numpy())
        if not np.isfinite(best).all():
            raise ValueError("Missing non-Jammer opportunity")
        relative.append((d["score_"+moment].to_numpy()-best))

    values={
        "citizen_periods":np.ones(len(c)),
        **{k:c[k].to_numpy() for k in ("mu_pre","mu_post","sd_pre","sd_post")},
        "q_D":c.q_jammer.to_numpy(),"Q_D":c.Q_jammer.to_numpy(),
        "d":c.c_jammer_direct.to_numpy(),"r":c.c_jammer_relayed.to_numpy(),"gamma_D":c.gamma.to_numpy(),
        "jammer_expected_probability":d.substantive_probability.to_numpy(),
        "jammer_sampling_probability":d.sampling_probability.to_numpy(),
        "jammer_realized_request_share":d.requested.to_numpy()/20.,
        "jammer_delivery_share":d.delivered.to_numpy()/20.,
        "jammer_score_pre":d.score_pre.to_numpy(),"jammer_score_post":d.score_post.to_numpy(),
        "jammer_relative_score_pre":relative[0],"jammer_relative_score_post":relative[1],
    }
    for kind in ("latent","behavior"):
        for phase in ("pre","post"):
            values[f"jammer_{kind}_rank_one_{phase}"]=rank_one(d[f"{kind}_{phase}"])
    record={k:ratio_pair(v) for k,v in values.items()}
    for klass in CLASSES:
        keep=(source.source_class==klass).to_numpy()
        idx=sidx[keep]
        count=np.bincount(idx,minlength=n*horizon)
        record[f"{klass}_available"]=ratio_pair(count)
        gap=source.loc[keep,"position_gap"].to_numpy()
        for label,val in (("signed_gap",gap),("absolute_gap",np.abs(gap)),
                          ("delivered_any",source.loc[keep,"delivered"].to_numpy()>0),
                          ("assigned_precision",source.loc[keep,"assigned_precision"].to_numpy())):
            record[f"{klass}_{label}"]=(np.bincount(idx,weights=val,minlength=n*horizon),count)

    moments=c.period.to_numpy(int)+1
    audit=c.audit.to_numpy(bool)
    by_role=np.tile(roles,horizon)
    answer=np.zeros((len(G_GROUPS),len(TARGETS),horizon+1,len(CALENDAR_METRICS),2))
    for j,g in enumerate(G_GROUPS):
        member=np.ones(len(c),bool) if g=="population" else by_role==g
        for k,when in enumerate(TARGETS):
            mask=member if when=="all" else member & (audit if when=="audit" else ~audit)
            totals={m:record[m] for m in CALENDAR_COUNTS}
            answer[j,k]=aggregate(record,moments,mask,horizon+1,totals,CALENDAR_METRICS)
            answer[j,k,0]=0.
        rows=[x for x in initial if g=="population" or x["role"]==g]
        for m,field in dict(mu_pre="mu",mu_post="mu",sd_pre="sd",sd_post="sd",Q_D="Q_jammer",
                            d="c_jammer_direct",r="c_jammer_relayed",gamma_D="gamma").items():
            answer[j,0,0,CALENDAR_METRICS.index(m)]=(sum(x[field] for x in rows),len(rows))
    return answer,relative,roles,audit,c.audit_ordinal.to_numpy(int)


def audit_arrays(events,relative,roles,audit_flags,ordinals,horizon,first):
    n=len(roles)
    aidx=indexes(events.citizen,events.audit_period,n,first)
    if not np.array_equal(np.sort(aidx),np.flatnonzero(audit_flags)):
        raise ValueError("Audit event ledger differs from citizen histories")
    event_ordinal=events.audit_ordinal.to_numpy(int)
    if not np.array_equal(ordinals[aidx],event_ordinal):
        raise ValueError("Invalid completed audit ordinal")
    size=int(event_ordinal.max())+1
    eligible_periods=events.eligible_periods.to_numpy(int)
    eligible=eligible_periods>0
    if not np.array_equal(~eligible,events.no_eligible_period.to_numpy(bool)):
        raise ValueError("Invalid audit risk or censoring flag")
    if not np.array_equal(np.isfinite(events.first_period_requests),eligible):
        raise ValueError("Invalid first eligible substantive uptake")
    person=events.citizen.to_numpy(int)
    time=events.audit_period.to_numpy(int)
    order=np.lexsort((time,person))
    p,t=person[order],time[order]
    has_next=np.r_[p[1:]==p[:-1],False]
    end=np.where(has_next,np.r_[t[1:],horizon],horizon)
    horizon_end=events.end_reason.eq("horizon").to_numpy()
    if not (np.array_equal(end-t-1,eligible_periods[order])
            and np.array_equal(~has_next,horizon_end[order])):
        raise ValueError("Invalid audit interval boundary")
    chosen=events.first_eligible_period.to_numpy(float)
    if not (np.array_equal(np.isfinite(chosen),eligible)
            and np.array_equal(chosen[eligible],time[eligible]+1)):
        raise ValueError("Invalid first eligible substantive period")
    expected=events.expected_requests_sum.to_numpy(float)
    first_share=np.where(eligible,events.first_period_requests.to_numpy(float)/20.,np.nan)
    if np.any((expected<0)|(expected>20*eligible_periods+1e-9)):
        raise ValueError("Invalid expected acquisition count")
    values={
        "audit_events":np.ones(len(events)),
        "eligible_events":eligible,"no_eligible_events":~eligible,
        "horizon_closed_events":horizon_end,"censored_by_next_audit":~eligible & ~horizon_end,
        "censored_at_horizon":~eligible & horizon_end,"eligible_substantive_periods":eligible_periods,
        "audit_period":events.audit_period.to_numpy(),
        "jammer_score_pre":events.score_pre.to_numpy(),"jammer_score_post":events.score_post.to_numpy(),
        "relative_score_pre":relative[0][aidx],"relative_score_post":relative[1][aidx],
        "next_substantive_expected_probability":np.divide(expected,20.*eligible_periods,
                         out=np.full(len(events),np.nan),where=eligible),
        "first_substantive_request_share":first_share,
        "first_substantive_uptake_any":np.where(eligible,first_share>0,np.nan),
    }
    for name in ("latent","behavior"):
        for moment in ("pre","post"):
            values[f"{name}_rank_one_{moment}"]=rank_one(events[f"{name}_{moment}"])
    for k in ("jammer_score","relative_score","latent_rank_one","behavior_rank_one"):
        values[k+"_change"]=values[k+"_post"]-values[k+"_pre"]
    record={k:ratio_pair(v) for k,v in values.items()}
    record["expected_probability_at_risk_pooled"]=(expected,20.*eligible_periods)
    roles=roles[aidx % n]
    return np.asarray([
        aggregate(record,event_ordinal,np.ones(len(events),bool) if role=="population" else roles==role,
                  size,{m:record[m] for m in AUDIT_COUNT},AUDIT_METRICS) for role in G_GROUPS
    ])


def run_feedback(folder,states):
    terminal={c["citizen"]:c for c in states["terminal"]}
    initial=[c for c in states["checkpoints"] if c["h"]==0]
    if len(initial)!=100 or set(c["role"] for c in terminal.values())!={"gateway","ordinary"}:
        raise ValueError("Missing G initial states or roles")
    c=read_columns(folder,"citizen",("period","citizen","audit","audit_ordinal",
                    "mu_pre","mu_post","sd_pre","sd_post","q_jammer","Q_jammer",
                    "c_jammer_direct","c_jammer_relayed","gamma"))
    s=read_columns(folder,"source",("period","citizen","source","source_class","position_gap",
                    "score_pre","score_post","latent_pre","latent_post","behavior_pre","behavior_post",
                    "substantive_probability","sampling_probability","requested","delivered","assigned_precision"))
    a=read_columns(folder,"audit",("citizen","audit_period","audit_ordinal","score_pre","score_post",
                    "latent_pre","latent_post","behavior_pre","behavior_post","eligible_periods",
                    "expected_requests_sum","first_eligible_period","first_period_requests","end_reason","no_eligible_period"))
    calendar,relative,roles,flags,ordinals=calendar_arrays(c,s,terminal,initial,HORIZON)
    return calendar,audit_arrays(a,relative,roles,flags,ordinals,HORIZON,min(terminal))
