"""Compute catalog evidence against Adaptive under matched search conditions."""
import argparse
import holdout_audit as h
import numpy as np
from catalog_support import Support, build_index
from run_dense import setup
from run_bm25 import BASE
from run_adaptive import adaptive_rank

RESULTS = BASE/"outputs/support_audit"
INDEX = h.SOURCE/"fragments"


def select_run(which):
    if which=="confirmation":
        from confirmation_split import select_split
        select_split()
        return h.OUT/"adaptive", "new"
    return BASE/"outputs/adaptive_audit","old"


def keys(tag,views):
    if views==5:
        return [(tag+"_strict", np.arange(5))]
    return [(f"{tag}_{family}_{t}", np.roll(np.arange(5),2*t)[2:])
            for family in ("projected","reference") for t in range(3)]


def score(which, views):
    setup()
    folder, tag = select_run(which)
    items, y, valid, groups=h.split()
    rows, tr=groups[tag], np.flatnonzero(~valid)
    assert not np.isin(y[rows],y[tr]).any()
    build_index(h.DATA,INDEX)
    support=Support(INDEX,h.SOURCE)
    out=RESULTS/which
    out.mkdir(parents=True,exist_ok=True)
    pool=np.load(h.CACHE/"fit/train_gold.multi_ids.npy")
    for size in views:
        support.train(tr, y[tr], pool, size)
        for name,pos in keys(tag,size):
            with np.load(folder/(name+".npz")) as d:
                ids=np.hstack([d["ids"],d["extra"]])
            values=support.predict(rows,pos,ids)
            np.save(out/(name+".npy"), values)
            print("Saved",name,flush=True)


def report(which):
    import csv
    from audit_summary import boot, ci
    from run_adaptive import adaptive_scores
    from run_support import refine
    from evaluate_outputs import sha256_file
    folder, tag = select_run(which)
    if which=="confirmation":
        expected="61f314f0e0355abc65e4636ed32913d060a2078abeb781fe494bb182890028d3"
        assert sha256_file(h.OUT/"bm25/split.json")==expected
    _, y, valid, groups = h.split()
    rows=groups[tag]
    rng=np.random.default_rng(20261222)
    results,detail=[],[]
    dest=RESULTS/which
    for family in ("projected","reference","strict"):
        batches=[]
        for t in range(1 if family=="strict" else 3):
            name=tag+("_strict" if family=="strict" else f"_{family}_{t}")
            with np.load(folder/(name+".npz")) as f:
                d=dict(f)
            pair=np.load(folder/(name+"_pairs.npy"))
            ids, scores, _=adaptive_scores(d,pair)
            baseline=adaptive_rank(d,pair)
            evidence=np.load(dest/(name+".npy"))
            direct,final=refine(ids,scores,evidence)
            assert not (np.diff(np.sort(final,axis=1),axis=1)==0).any()
            if family=="strict":
                known=np.zeros(len(rows),bool)
            else:
                ref=np.random.default_rng(h.SEED+t).permutation(rows)[:len(rows)//2]
                known=np.isin(rows,ref)
            hit=lambda r:(r[:,:10]==y[rows,None]).any(1)
            if which=="development":
                with np.load(folder/f"hits_old_{family}.npz") as before:
                    assert np.array_equal(before["adaptive"][:,t],hit(baseline))
            layer=dict(available=known, adaptive=hit(baseline), direct=hit(direct), support=hit(final))
            batches.append(layer)
            detail.append(dict(trial=name, n=len(rows),**{key:int(v.sum()) for key,v in layer.items()}))
        v={k:np.column_stack([layer[k] for layer in batches]) for k in layer}
        np.savez(dest/(family+"_hits.npz"),**v)
        masks={"all":np.ones_like(v["available"])}
        if family!="strict":
            masks.update(with_ref=v["available"],without_ref=~v["available"])
        for method in ("support","direct"):
            delta=v[method].astype(int)-v["adaptive"].astype(int)
            for key,mask in masks.items():
                change=delta[mask]
                bootci=ci("delta_pp",boot(rng,delta,mask))
                record=dict(family=family, method=method, subset=key, products=int(mask.any(1).sum()),
                            observations=int(mask.sum()), adaptive_pct=round(100*v["adaptive"][mask].mean(),5),
                            revised_pct=round(100*v[method][mask].mean(),5), gained=int((change==1).sum()),
                            lost=int((change==-1).sum()),delta_pp=round(100*change.mean(),5),**bootci)
                results.append(record)
                if method=="support" or key=="all":
                    print(family,method,key,*(round(x,3) for x in list(record.values())[5:]),flush=True)
    for name,table in [("comparison",results),("rotations",detail)]:
        with (dest/(name+".csv")).open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.DictWriter(f,fieldnames=table[0].keys())
            w.writeheader()
            w.writerows(table)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("which",choices=("development","confirmation"))
    parser.add_argument("--views",type=int,choices=(3,5),nargs="+",default=[5,3])
    parser.add_argument("--report",action="store_true")
    args=parser.parse_args()
    if args.report:
        report(args.which)
    else:
        score(args.which,args.views)
