"""Fit two residual retrieval models and correct Catalog Support scores."""
import numpy as np
from contrast import BOUND, WEIGHT, Contrast, ensemble_scores, train_views
from run_dense import setup
from run_adaptive import arguments
from run_support import support_scores
from run_calibrated import changed, check_baseline
from run_reranker import sorted_predictions
from run_linked import write_run
from run_bm25 import load_records
from multiview import split_info
import torch


def main():
    args = arguments()
    setup()
    items, y, valid, _ = split_info(args.data_dir, args.outputs)
    queries = [v["query_id"] for v in load_records(args.data_dir,"test_queries.json")]
    filename = f"{args.student_id}_final.csv"
    with np.load(args.cache/"adaptive_scores.npz") as saved:
        ids, scores = saved["ids"], saved["scores"]
    if (len(set(queries))!=len(queries) or ids.shape!=(len(queries),140)
            or (ids<0).any() or (ids>=len(items)).any()):
        raise ValueError("Inconsistent candidates or test order")
    evidence = np.load(args.cache/"support_evidence.npy")
    _, base = support_scores(ids,scores,evidence)
    prior = sorted_predictions(base,ids)[:,:128]
    check_baseline(args.outputs/"support",prior,queries,items,filename)
    print("Verified Catalog Support",len(queries),flush=True)

    tr = np.flatnonzero(~valid)
    pool = np.load(args.cache/"train_gold.multi_ids.npy",mmap_mode="r")
    net = Contrast(args.cache,tr,y,pool[tr],test=True)
    test = np.arange(len(queries))+len(y)
    assert len(net.vec)==len(y)+len(queries) and len(net.products)==len(items)
    predictions = []
    checkpoint = {"center":net.center.cpu(), "fit_count":len(tr), "models":[]}
    for model,mix in train_views(net):
        predictions.append(net.signal(model,mix,test,np.arange(5),ids))
        weights = {k:v.detach().cpu() for k,v in model.state_dict().items()}
        checkpoint["models"].append({"mix":mix,"state_dict":weights})
    z = ensemble_scores(base,predictions)
    assert np.array_equal(np.isfinite(z),np.isfinite(base))
    ordered = sorted_predictions(z,ids)[:,:128]
    if np.any(np.diff(np.sort(ordered,axis=1),axis=1)==0):
        raise ValueError("Repeated candidate")
    shared = (ordered[:,:10,None]==prior[:,None,:10]).any(2).sum(1)
    metrics = dict(method="Contrastive ensemble reranking",training_queries=len(tr),
                   seeds=[42,43], epochs=8, averaged_epochs=5, hard_negatives=[0,8],
                   weight=WEIGHT, bound=BOUND, changed_vs_support=changed(prior,ordered),
                   mean_retained=float(shared.mean()), retained_at_least_8=int((shared>=8).sum()),
                   validation_note="Post-hoc product refit in outputs/last_audit/confirmation.")
    write_run("ensemble",args,queries,items,ordered,metrics)
    check_baseline(args.outputs/"ensemble",ordered,queries,items,filename)
    tmp = args.cache/"ensemble.part.pt"
    torch.save(checkpoint,tmp)
    tmp.replace(args.cache/"ensemble.pt")
    print("Verified",metrics,flush=True)


if __name__=="__main__":
    main()
