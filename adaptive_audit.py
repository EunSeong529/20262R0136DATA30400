"""Evaluate pre-defined reference routing rules on held-out products. No competition uploads."""
from holdout_audit import BASE, DATA, OUT, CACHE, SIZE, SEED, split
from run_adaptive import features, originals
from review_consistency import metadata, fit
import argparse
import numpy as np
from scipy import sparse

DEST = BASE / "outputs/adaptive_audit"
FAMILIES = ("reference", "projected", "strict")


def trials(group, family):
    if family == "strict":
        return [group + "_strict"]
    return [f"{group}_{family}_{i}" for i in range(3)]


def prepare(groups_to_build, families=FAMILIES, verify_previous=True):
    items, y, valid, groups = split()
    tr = np.flatnonzero(~valid)
    source = metadata(DATA, "train_gold")
    fitted = fit(CACHE/"fit", source[tr], y[tr], np.zeros(len(tr), dtype=bool), len(items))
    DEST.mkdir(parents=True, exist_ok=True)
    for tag in groups_to_build:
        rows = groups[tag]
        assert not np.intersect1d(tr, rows).size
        for family in families:
            for i, key in enumerate(trials(tag, family)):
                if family == "strict":
                    pos, lib, edge = None, tr, f"{tag}_strict.npz"
                    with np.load(CACHE / "linked_full.npz") as b:
                        ids, z = b["ids"][rows], b["logits"][rows]
                else:
                    pos = np.roll(np.arange(5), 2*i)
                    refs = np.random.default_rng(SEED+i).permutation(rows)[:SIZE//2]
                    lib, edge = np.r_[tr, refs], f"{tag}_rotation{i}.npz"
                    with np.load(CACHE / f"proxy{i}.npz") as b:
                        ids, z = b[tag+"_"+family+"_ids"], b[tag+"_"+family+"_logits"]
                graph = sparse.load_npz(CACHE / edge)
                d = features(ids, z, graph, lib, y, len(items), fitted, source[rows], source, pos)
                anchor, current, _ = originals(d)
                if verify_previous:
                    with np.load(OUT/(key+".npz")) as saved:
                        for name, ranked in [("anchor",anchor), ("consistency",current)]:
                            assert np.array_equal((ranked[:, :10] == y[rows, None]).any(1), saved[name])
                        assert np.array_equal(np.isin(rows, lib), saved["available"])
                else:
                    assert np.isin(rows,lib).sum() == (0 if pos is None else SIZE//2)
                np.savez(DEST/(key+".npz"), **d)
                print("Verified", key, flush=True)


def data(key):
    with np.load(DEST/(key+".npz")) as f:
        return dict(f)


def pairs(tags, families=("projected","reference","strict")):
    from pair_evidence import Pairs
    from run_dense import setup
    setup()
    items, y, valid, groups = split()
    tr = np.flatnonzero(~valid)
    matcher = Pairs(argparse.Namespace(data_dir=DATA, cache=CACHE), tr)
    matcher.fit(tr, np.load(CACHE / "fit/train_gold.multi_ids.npy"), y, len(items))
    for tag in tags:
        rows = groups[tag]
        for family in families:
            for i, key in enumerate(trials(tag, family)):
                pos, library = None, tr
                if family != "strict":
                    pos = np.roll(np.arange(5), 2*i)
                    library = np.r_[tr, np.random.default_rng(SEED+i).permutation(rows)[:SIZE//2]]
                score = matcher.score(data(key), rows, library, y, len(items), pos)
                np.save(DEST/(key+"_pairs.npy"), score)
                print("Scored", key, flush=True)


def compare():
    import csv
    from audit_summary import boot, ci
    from run_adaptive import adaptive_rank, consensus_scores, availability
    from sklearn.metrics import roc_auc_score
    _, y, _, groups = split()
    rng = np.random.default_rng(20261219)
    rows, detail, routing = [], [], []
    for family in FAMILIES:
        for tag in ("old","new"):
            gold = y[groups[tag]]
            arrays = []
            for key in trials(tag, family):
                d = data(key)
                base, current, _ = originals(d)
                score, med = consensus_scores(d)
                prob = availability(d, score, med)
                use_ref = prob >= .5
                pair = np.load(DEST/(key+"_pairs.npy"))
                ranked = adaptive_rank(d, pair)
                assert not (np.diff(np.sort(ranked, axis=1), axis=1)==0).any()
                # Only this evaluation stage reads the true availability and gold IDs.
                with np.load(OUT/(key+".npz")) as prev:
                    has = prev["available"]
                    anchor90 = prev["anchor90"] if "anchor90" in prev else prev["anchor"]
                    anchor = (base[:,:10] == gold[:,None]).any(1)
                    old = (current[:,:10] == gold[:,None]).any(1)
                    assert np.array_equal(anchor, prev["anchor"]) and np.array_equal(old, prev["consistency"])
                result = dict(available=has, consistency=old, anchor=anchor, anchor90=anchor90,
                              oracle=np.where(has, old, anchor), switch=np.where(use_ref, old, anchor),
                              switch90=np.where(use_ref, old, anchor90),
                              adaptive=(ranked[:,:10] == gold[:,None]).any(1))
                arrays.append(result)
                detail.append(dict(trial=key, n=len(gold), **{k:int(v.sum()) for k,v in result.items()}))
                routing.append(dict(trial=key, chose_consistency=int(use_ref.sum()),
                                    correct=int((use_ref==has).sum()), n=len(gold),
                                    auc=round(roc_auc_score(has, prob),6) if has.any() else ""))
            v = {k:np.column_stack([a[k] for a in arrays]) for k in arrays[0]}
            np.savez(DEST/f"hits_{tag}_{family}.npz", **v)
            slices = {"all": np.ones_like(v["available"])}
            if family != "strict":
                slices.update(with_ref=v["available"], without_ref=~v["available"])
            for subset, mask in slices.items():
                for method in ("adaptive","switch","switch90","oracle","anchor","anchor90"):
                    left, right = v["consistency"], v[method]
                    delta = right.astype(int) - left.astype(int)
                    interval = ci("gain_pp", boot(rng, delta, mask))
                    entry = dict(family=family, group=tag, subset=subset, method=method,
                                 products=int(mask.any(1).sum()), observations=int(mask.sum()),
                                 baseline_pct=round(100*left[mask].mean(),5),
                                 method_pct=round(100*right[mask].mean(),5),
                                 gained=int((delta[mask]>0).sum()), lost=int((delta[mask]<0).sum()),
                                 gain_pp=round(100*delta[mask].mean(),5), **interval)
                    rows.append(entry)
                    if subset=="all" and method in ("adaptive","switch","oracle") or method=="adaptive" and tag=="new":
                        print(family,tag,subset,method,*(round(x,3) for x in list(entry.values())[6:]),flush=True)
    for name, records in [("comparison",rows),("rotations",detail),("routing",routing)]:
        with (DEST/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as fp:
            w=csv.DictWriter(fp, fieldnames=records[0].keys())
            w.writeheader()
            w.writerows(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", nargs="+", choices=["old","new"])
    p.add_argument("--pairs", nargs="+", choices=["old","new"])
    p.add_argument("--compare", action="store_true")
    args = p.parse_args()
    if args.prepare:
        prepare(args.prepare)
    if args.pairs:
        pairs(args.pairs)
    if args.compare:
        compare()
