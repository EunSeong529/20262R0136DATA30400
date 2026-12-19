"""Transfer soft catalog evidence through recovered review-group links."""
import argparse
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.special import softmax
from lexical_candidates import save_array
from run_bm25 import BASE
from run_multiview import adjust


def csr(ids, scores, n):
    step = ids.shape[1]
    out = sparse.csr_matrix((scores.astype("f").ravel(), ids.ravel().copy(),
                             np.arange(0, ids.size+1, step)), shape=(len(ids), n))
    out.sort_indices()
    return out


def paths(cache):
    lists = []
    for name in ("train_gold", "test_queries"):
        ids = np.load(cache / (name+".partner_ids.npy"))
        scores = np.load(cache / (name+".partner_logits.npy"))
        lists.append((ids, scores))
    # Favor mutually retrieved pairs. Keep a small one-direction contribution.
    left, right = [csr(ids, np.exp(1.5*s), len(lists[1-j][0])) for j, (ids,s) in enumerate(lists)]
    both = left.multiply(right.T).sqrt()
    return (both + .05*left).tocsr(), (both.T + .05*right).tocsr()


def select(mat, ids):
    return np.asarray(mat[np.repeat(np.arange(len(ids)),ids.shape[1]), ids.ravel()]).reshape(ids.shape)


def references(cache, split, n):
    name = "train_gold" if split == "validation" else "test_queries"
    ids = np.load(cache / (name+".multi_ids.npy"))
    z = adjust(np.load(cache / ("multi_"+split+"_pool.npy")), ids, n)
    order = np.lexsort((ids,-z),axis=1)[:,:64]
    return np.take_along_axis(ids,order,1), np.take_along_axis(z,order,1)


def features(graph, ref, s, candidates, n):
    # A diffuse edge or a non-specific product contributes less than an exclusive match.
    p = csr(ref, softmax(s/1.15, axis=1), n)
    sharp = csr(ref, softmax(s/.65, axis=1), n)
    broad = csr(ref, softmax(s/2., axis=1), n)
    weight = np.asarray(graph.sum(0)).ravel()
    row = np.asarray(graph.sum(1))
    norm = graph.multiply(1/(2.+weight)).tocsr()
    marginal = np.asarray(p.sum(0)).ravel()
    foreign = np.asarray(sharp.T @ np.log1p(weight)).ravel()
    result = []
    for i in range(0,len(candidates),512):
        sl = slice(i,i+512)
        ids = candidates[sl]
        g = graph[sl]
        a = select(g @ p, ids)
        b = select(g @ sharp, ids)
        c = select(g @ broad, ids)
        d = select(norm[sl] @ p, ids)
        e = select(g.power(2) @ p.power(2), ids)
        z = np.log1p(20*a)
        cols = [z, np.log1p(20*b), np.log1p(20*c), np.log1p(100*d),
                np.log1p(20*np.sqrt(e)), np.sqrt(e)/(a+.001),
                a/(row[sl]+1), z-z.max(1,keepdims=True), z-z.mean(1,keepdims=True),
                np.log1p(10*marginal[ids]), np.log1p(10*foreign[ids]),
                np.log1p(10*a/(.1+marginal[ids])), np.broadcast_to(np.log1p(row[sl]),ids.shape)]
        result.append(np.stack(cols,2).astype("f"))
    return np.concatenate(result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    args=parser.parse_args()
    cache=args.cache
    n = len(np.load(cache / "catalog.npy",mmap_mode="r"))
    g,h=paths(cache)
    for name, graph, ref in (("train_gold",g,"test"),("test_queries",h,"validation")):
        print("Aggregating", name, flush=True)
        ids = np.load(cache/(name+".multi_ids.npy"))
        r, s = references(cache,ref,n)
        save_array(cache/(name+".paths.npy"), features(graph, r, s, ids, n))


if __name__ == "__main__":
    main()
