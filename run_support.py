"""Bounded catalog support for Adaptive using the same candidates."""
import numpy as np
from catalog_support import Support, build_index
from run_adaptive import arguments, competition, test_inputs, test_pairs, save_evidence
from run_calibrated import changed, check_baseline
from run_reranker import sorted_predictions
from run_linked import write_run
from run_bm25 import load_records
from run_dense import setup
from multiview import split_info

# Frozen on the old tuning products, before scoring the confirmation split.
WEIGHT = .6
BOUND = 4.
RIVAL_WEIGHT = .5
RIVAL_CAP = 2.


def support_scores(ids, scores, evidence):
    """Retain the duplicate masks and use a bounded additive correction."""
    if ids.shape != scores.shape or scores.shape != evidence.shape or not np.isfinite(evidence).all():
        raise ValueError("Candidate alignment or support scores invalid")
    if np.isnan(scores).any() or np.isposinf(scores).any() or (np.isfinite(scores).sum(1)<100).any():
        raise ValueError("Missing or invalid Adaptive scores")
    # The 128 original candidates precede the 12 extra items in this cache.
    cutoff = np.partition(evidence[:, :128], -10, axis=1)[:, [-10]]
    signal = np.clip(evidence - cutoff, -BOUND, BOUND)
    weighted = scores + WEIGHT * signal
    refined = weighted - RIVAL_WEIGHT * np.minimum(competition(ids, weighted), RIVAL_CAP)
    return weighted, refined


def refine(ids, scores, evidence):
    weighted, refined = support_scores(ids, scores, evidence)
    return sorted_predictions(weighted, ids)[:, :128], sorted_predictions(refined, ids)[:, :128]


def main():
    setup()
    args = arguments(support_cache=True)
    items, y, valid, _ = split_info(args.data_dir, args.outputs)
    queries = [v["query_id"] for v in load_records(args.data_dir,"test_queries.json")]
    cache = args.cache/"adaptive_scores.npz"
    if not cache.exists():
        d, _, _ = test_inputs(args)
        save_evidence(args.cache, d, test_pairs(args,d))
    with np.load(cache) as saved:
        ids, scores = saved["ids"], saved["scores"]
    if ids.shape != (len(queries),140) or (ids<0).any() or (ids>=len(items)).any():
        raise ValueError("Invalid Adaptive candidate cache")
    filename = f"{args.student_id}_final.csv"
    baseline = sorted_predictions(scores, ids)[:, :128]
    check_baseline(args.outputs/"adaptive", baseline, queries, items, filename)
    print("Verified Adaptive baseline", len(queries),flush=True)
    folder = args.cache/"fragments"
    build_index(args.data_dir, folder)
    scorer = Support(folder,args.cache)
    tr = np.flatnonzero(~valid)
    pool = np.load(args.cache/"train_gold.multi_ids.npy",mmap_mode="r")
    scorer.train(tr, y[tr], pool[tr], 5)
    test = np.arange(len(queries))+len(y)
    evidence = scorer.predict(test, np.arange(5), ids)
    direct, final = refine(ids,scores,evidence)
    if np.any(np.diff(np.sort(final,axis=1),axis=1)==0):
        raise ValueError("Duplicate candidates in rankings")
    metrics = dict(method="Catalog support reranking", training_queries=len(tr),
                   catalog_weight=WEIGHT, evidence_limit=BOUND, competition_weight=RIVAL_WEIGHT,
                   competition_limit=RIVAL_CAP, changed_vs_adaptive=changed(baseline,final),
                   changed_by_competition=changed(direct,final),
                   validation_note="Separate product-group confirmation in outputs/support_audit.")
    if not args.cache_only:
        write_run("support", args, queries, items, final, metrics)
    check_baseline(args.outputs/"support",final,queries,items,filename)
    path = args.cache / "support_evidence.npy"
    tmp = path.with_suffix(".part.npy")
    np.save(tmp,evidence)
    tmp.replace(path)
    print("Checked file",metrics,flush=True)


if __name__=="__main__":
    main()
