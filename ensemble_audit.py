"""Paired comparison of a fixed contrastive ensemble against Catalog Support."""
import argparse
import csv
import numpy as np
from last_audit import OUT, datasets, sorted_predictions, h
from contrast import ensemble_scores
from audit_summary import boot, ci
from evaluate_outputs import sha256_file


def save(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate(group):
    folder = OUT/group
    rng = np.random.default_rng(20261223)
    summary, details = [], []
    for family in ('strict','projected','reference'):
        blocks = []
        for b in datasets(group,[family]):
            if group == "confirmation":
                assert sha256_file(h.OUT/"bm25/split.json") == "61f314f0e0355abc65e4636ed32913d060a2078abeb781fe494bb182890028d3"
            t = [np.load(folder/(b['name']+f'_contrast{j}.npy')) for j in (0,1)]
            z = ensemble_scores(b["base"],t)
            def hit(logits):
                ordered = sorted_predictions(logits,b["ids"])[:,:128]
                assert not np.any(np.diff(np.sort(ordered,axis=1),axis=1)==0)
                return (ordered[:,:10] == b["gold"][:,None]).any(1)
            old, new = hit(b["base"]), hit(z)
            avail = b["available"]
            assert len(old)==2000 and len(np.unique(b["gold"]))==2000
            if blocks:
                assert np.array_equal(b["rows"],rows)
            rows = b["rows"]
            blocks.append(dict(support=old,ensemble=new,available=avail))
            details.append(dict(trial=b["name"],n=len(old),support=old.sum(),ensemble=new.sum(),
                                gained=(new & ~old).sum(),lost=(old & ~new).sum()))
        layer = {k:np.column_stack([block[k] for block in blocks]) for k in blocks[0]}
        np.savez(folder/(family+"_hits.npz"), **layer)
        x,y,ref = layer["support"],layer["ensemble"],layer["available"]
        masks = dict(all=np.ones_like(x))
        if family!="strict":
            masks.update(with_ref=ref, without_ref=~ref)
        for name,mask in masks.items():
            change = y.astype(int)-x.astype(int)
            values = boot(rng, change, mask)
            rec = dict(condition=family,subset=name,products=mask.any(1).sum(),trials=mask.sum(),
                       support=x[mask].mean(),ensemble=y[mask].mean(),delta_pp=100*change[mask].mean(),
                       gained=(change[mask]>0).sum(),lost=(change[mask]<0).sum(),**ci("delta_pp",values))
            summary.append(rec)
            print(family,name,*(round(v,4) for v in list(rec.values())[4:]),flush=True)
    save(folder/"comparison.csv",summary)
    save(folder/"rotations.csv",details)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group",choices=["development","confirmation"])
    evaluate(parser.parse_args().group)
