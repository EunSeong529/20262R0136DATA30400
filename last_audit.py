"""Matched post-hoc evaluation against Catalog Support."""
import argparse
import numpy as np
from support_audit import select_run, RESULTS
import holdout_audit as h
from run_adaptive import adaptive_scores, competition
from run_support import support_scores
from run_reranker import sorted_predictions
from run_dense import setup
from run_bm25 import SEED

OUT=h.BASE/"outputs/last_audit"


def datasets(group, families):
    folder,tag=select_run(group)
    items,y,valid,groups=h.split()
    tr,rows=np.flatnonzero(~valid),groups[tag]
    assert not np.intersect1d(y[tr],y[rows]).size
    for family in families:
        for i in range(1 if family=="strict" else 3):
            if family=="strict":
                name=tag+"_strict"
                library=tr
                pos,other=np.arange(5),np.arange(5)
            else:
                name=f"{tag}_{family}_{i}"
                refs=np.random.default_rng(SEED+i).permutation(rows)[:len(rows)//2]
                library=np.r_[tr,refs]
                order=np.roll(np.arange(5),2*i)
                pos,other=order[2:],order[:2]
            with np.load(folder/(name+".npz")) as f:
                d=dict(f)
            pairs=np.load(folder/(name+"_pairs.npy"))
            ids,scores,_=adaptive_scores(d,pairs)
            support=np.load(RESULTS/group/(name+".npy"))
            raw,base=support_scores(ids,scores,support)
            gold=y[rows]
            with np.load(RESULTS/group/(family+"_hits.npz")) as saved:
                assert np.array_equal((sorted_predictions(base,ids)[:,:10]==gold[:,None]).any(1),saved["support"][:,i])
                assert np.array_equal(np.isin(rows,library),saved["available"][:,i])
            yield dict(name=name,family=family,ids=ids,n=len(items),y=y,train=tr,rows=rows,library=library,
                       pos=pos,other=other,raw=raw,base=base,known=np.isin(ids,y[library]),gold=gold,
                       available=np.isin(rows,library))


def prepare(group):
    from group_evidence import Evidence
    setup()
    out=OUT/group
    out.mkdir(exist_ok=True,parents=True)
    model=None
    for b in datasets(group,("strict","projected","reference")):
        if model is None:
            model=Evidence(h.SOURCE,h.DATA,b["train"],False)
        x=model.score(b["ids"],b["y"],b["rows"],b["library"],b["pos"],b["other"],b["n"])
        np.save(out/(b["name"]+"_gaps.npy"),x)
        print("Pair evidence",b["name"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=("development","confirmation"))
    p.add_argument("--prepare",action="store_true")
    args=p.parse_args()
    if args.prepare:
        prepare(args.group)
