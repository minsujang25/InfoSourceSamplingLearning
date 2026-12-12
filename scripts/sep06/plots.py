"""Figures from the analysis tables, using a non-interactive local backend."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .statistics import GROUPS, POLICIES


NAMES=dict(adaptive="Adaptive",frozen="Frozen",neutral="Neutral",
           random_adaptive="Random adaptive",random_frozen="Random frozen")
COLORS=dict(zip(POLICIES,("#0072B2","#009E73","#555555","#D55E00","#8E5C9C")))
G_LABELS={"population":"Population","gateway":"Gateway","ordinary":"Ordinary"}
G_STEPS=(
    ("mu_post","all","Mean belief after period"),
    ("jammer_latent_rank_one_post","audit","Jammer latent rank-one share after audit"),
    ("jammer_behavior_rank_one_post","all","Jammer behavioral rank-one share"),
    ("jammer_expected_probability","substantive","Expected Jammer request probability"),
    ("jammer_realized_request_share","substantive","Realized Jammer request share"),
    ("Q_D","all","Cumulative direct Jammer precision"),
)
G_EVENTS=(
    ("relative_score_change","Change in relative Jammer score"),
    ("latent_rank_one_change","Change in latent rank-one share"),
    ("behavior_rank_one_change","Change in behavioral rank-one share"),
    ("next_substantive_expected_probability","Expected acquisition to next audit"),
    ("first_substantive_uptake_any","Any uptake at first eligible period"),
    ("eligible_events","Eligible events per seed"),
)


def trace(ax,data,x,policy,style,band=False):
    d=data.sort_values(x)
    if d.empty or not np.isfinite(d.estimate).any():
        return
    color=COLORS[policy]
    ax.plot(d[x],d.estimate,color=color,linestyle=style,linewidth=1.4)
    if band:
        ax.fill_between(d[x],d.ci_low,d.ci_high,color=color,alpha=.12,linewidth=0)


def legend(fig):
    handles=[Line2D([0],[0],color=COLORS[p],label=NAMES[p]) for p in POLICIES]
    handles += [Line2D([0],[0],color="black",linestyle=style,label=label)
                for style,label in (("--","Low"),("-","High"))]
    fig.legend(handles=handles,loc="outside lower center",ncol=4,frameon=False)


def focal_ecdf(folder,cells):
    df=pd.read_csv(folder/"ecdf_common_grid.csv.gz",dtype={"axis_value":str},
                   usecols=["section","estimand","suite","axis_value","group","policy","x","estimate"])
    df=df[(df.section=="focal")&(df.estimand=="level")]
    levels={cid:c["level"] for cid,c in cells.items()}
    for suite,groups in GROUPS.items():
        fig,axes=plt.subplots(1,3,figsize=(12,4.1),sharey=True,layout="constrained")
        for ax,g in zip(axes,groups):
            grouped=df[(df.suite==suite)&(df.group==g)]
            for (cid,p),d in grouped.groupby(["axis_value","policy"]):
                d=d.sort_values("x")
                ax.step(d.x,d.estimate,where="post",color=COLORS[p],
                        linestyle="--" if levels[cid]=="low" else "-",linewidth=1.2)
            ax.axvline(2.,color="0.58",linewidth=.8,linestyle=":")
            ax.set(title=g.replace("_"," ").title(),xlabel="Terminal belief",ylim=(-.02,1.02))
        axes[0].set_ylabel("Seed-averaged ECDF")
        fig.suptitle(f"Experiment {suite} | Terminal belief distributions")
        legend(fig)
        fig.savefig(folder/f"focal_ecdf_{suite}.png",dpi=180)
        plt.close(fig)


def g_figure(folder,cells,table,measures,x,name,xlabel):
    level={cid:c["level"] for cid,c in cells.items()}
    for group,glabel in G_LABELS.items():
        fig,axes=plt.subplots(len(measures),2,figsize=(12,2.1*len(measures)+1),
                              sharex=True,layout="constrained")
        for idx,(*keys,title) in enumerate(measures):
            left,right=axes[idx]
            d=table[(table.group==group)&(table.metric==keys[0])]
            if len(keys)==2:
                d=d[d.target==keys[1]]
            for (cid,p),q in d[d.estimand=="level"].groupby(["axis_value","policy"]):
                trace(left,q,x,p,"--" if level[cid]=="low" else "-")
            for p,q in d[d.estimand=="high_minus_low"].groupby("policy"):
                trace(right,q,x,p,"-",band=True)
            right.axhline(0,color="0.65",linewidth=.7)
            left.set_ylabel(title,fontsize=8)
            if idx==0:
                left.set_title("Low and high levels")
                right.set_title("Paired high − low (pointwise 95% interval)")
        for ax in axes[-1]:
            ax.set_xlabel(xlabel)
        fig.suptitle(f"G feedback | {glabel}")
        legend(fig)
        fig.savefig(folder/f"g_{name}_{group}.png",dpi=160)
        plt.close(fig)


def write_figures(folder,cells):
    focal_ecdf(folder,cells)
    columns=["estimand","axis_value","policy","group","target","h_after","metric",
             "estimate","ci_low","ci_high","ci_requested"]
    parts=[]
    for chunk in pd.read_csv(folder/"g_calendar.csv.gz",usecols=columns,chunksize=150_000,
                            dtype={"axis_value":str}):
        selected=chunk[chunk.ci_requested & chunk.metric.isin([m[0] for m in G_STEPS])]
        if not selected.empty:
            parts.append(selected)
    fixed=pd.concat(parts,ignore_index=True)
    g_figure(folder,cells,fixed,G_STEPS,"h_after","calendar","Completed periods (h)")
    audit=pd.read_csv(folder/"g_audit.csv.gz",dtype={"axis_value":str})
    g_figure(folder,cells,audit,G_EVENTS,"audit_ordinal","audit","Completed audit ordinal")
