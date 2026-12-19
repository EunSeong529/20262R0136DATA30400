"""One-hop evidence from soft query-product links in the opposite pool."""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import softmax
from scipy import sparse

from lexical_candidates import save_array
from run_bm25 import BASE, load_records
from run_dense import setup
from run_multiview import adjust

POOLS = ("train_gold", "test_queries")


def reference(cache, name, n):
    """Use only predictions as links, including when the reference pool is labeled."""
    candidates = np.load(cache / (name + ".multi_ids.npy"))
    split = "validation" if name == "train_gold" else "test"
    logits = np.load(cache / ("multi_" + split + "_pool.npy"))
    prob = softmax(adjust(logits, candidates, n) / 1.1, axis=1)
    # Invert the sparse query-product edges and keep each item's strongest supporters.
    k = 4
    order = np.lexsort((-prob.ravel(), candidates.ravel()))
    doc = candidates.ravel()[order]
    counts = np.bincount(doc, minlength=n)
    position = np.arange(len(doc)) - np.repeat(counts.cumsum() - counts, counts)
    good = position < k
    ids = np.zeros((n, k), dtype=np.int64)
    mass = np.zeros((n, k), dtype=np.float32)
    ids[doc[good], position[good]] = order[good] // candidates.shape[1]
    mass[doc[good], position[good]] = prob.ravel()[order[good]]
    return torch.from_numpy(ids).cuda(), torch.from_numpy(mass).cuda()


def query_info(args, name, rows=None):
    v = torch.from_numpy(np.load(args.cache / (name + ".npy"))).cuda().mean(1)
    normalized = F.normalize(v)
    q = F.normalize(normalized - normalized.mean(0))
    data = load_records(args.data_dir, name + ".json")
    if rows is not None:
        data = [data[i] for i in rows]
    assert len(data) == len(q)
    times = np.array([sorted(r["timestamp"] for r in rec["reviews"]) for rec in data]) / 86400000.
    ratings = np.array([[r["rating"] for r in rec["reviews"]] for rec in data])
    aux = np.column_stack([times.mean(1), times.std(1), times[:, 0], times[:, -1],
                           ratings.mean(1), ratings.std(1), times])
    return q, torch.tensor(aux, device="cuda", dtype=torch.float32)


def word_matches(votes, term_weight, rows, neighbors):
    """Agreement on rare terms across the two groups, weighted by separate review counts."""
    n, k = neighbors.shape
    mat = votes[np.repeat(rows, k)].multiply(votes[neighbors.ravel()]).tocsr()
    counts = np.diff(mat.indptr)
    where = np.repeat(np.arange(n * k), counts)
    wt = term_weight[mat.indices]
    def summed(w):
        return np.bincount(where, weights=w, minlength=n*k).reshape(n, k)
    peak = np.zeros(n*k)
    active = np.flatnonzero(counts)
    if len(active):
        peak[active] = np.maximum.reduceat(wt * mat.data, mat.indptr[active])
    return np.stack([counts.reshape(n,k), summed(wt), summed(wt * mat.data),
                     summed(wt**2 * mat.data), peak.reshape(n,k)], axis=2).astype("f")


def details(args, j, pools, choices):
    votes = sparse.load_npz(args.cache / "votes.npz")
    votes.sort_indices()
    wt = np.log((votes.shape[0] + 1) / (np.bincount(votes.indices, minlength=votes.shape[1]) + .5))
    q, r = [torch.from_numpy(np.load(args.cache / (POOLS[k] + ".npy"))).cuda() for k in (j,1-j)]
    qtime, rtime = [pools[k][1][:, 6:] for k in (j,1-j)]
    shift = len(pools[0][0])
    out = []
    for start in range(0, len(q), 64):
        sl = slice(start, start+64)
        nb = choices[sl]
        times = qtime[sl, None, :]
        others = rtime[nb]
        distances = (times[:, :, :, None] - others[:, :, None, :]).abs()
        extent = torch.maximum(times[:,:,4], others[:,:,4]) - torch.minimum(times[:,:,0], others[:,:,0])
        span = 90. + extent
        gaps = (times - others).abs()
        pair = q[sl, None] @ r[nb].transpose(-1, -2)
        features = [gaps.mean(2)/span, gaps.amax(2)/span, distances.amin(3).mean(2)/span,
                    distances.amin(2).mean(2)/span, distances.amin((2,3)), extent,
                    (torch.minimum(times[:,:,4], others[:,:,4])-torch.maximum(times[:,:,0], others[:,:,0]))/span,
                    pair.mean((2,3)), pair.amax((2,3)), pair.amin((2,3)),
                    pair.amax(2).mean(2), pair.amax(3).mean(2), pair.std((2,3))]
        words = word_matches(votes, wt, np.arange(start,start+len(nb))+j*shift, nb.cpu().numpy()+(1-j)*shift)
        out.append(np.concatenate([torch.stack(features, 2).cpu().numpy(), words], axis=2))
    save_array(args.cache / (POOLS[j] + ".details.npy"), np.concatenate(out))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    args = parser.parse_args()
    setup()
    pools = [query_info(args, name) for name in POOLS]
    compute_neighbors(args, pools)


@torch.inference_mode()
def compute_neighbors(args, pools, directions=(0, 1)):
    n = len(np.load(args.cache / "catalog.npy", mmap_mode="r"))
    for j in directions:
        name = POOLS[j]
        print("Building opposite-pool links", name, flush=True)
        anchors, mass = reference(args.cache, POOLS[1-j], n)
        ids = np.load(args.cache / (name + ".multi_ids.npy"))
        q, stats = pools[j]
        r, refstats = pools[1-j]
        reverse = torch.cat([(t @ q.T).topk(32).values for t in r.split(512)])
        output, choices = [], []
        for start in range(0, len(ids), 256):
            sl = slice(start, start+256)
            docs = torch.as_tensor(ids[sl], dtype=torch.long, device="cuda")
            nb = anchors[docs]
            probs = mass[docs]
            scores = q[sl] @ r.T
            peak = scores.topk(32).values
            sim = scores.gather(1, nb.flatten(1)).view_as(probs)
            delta = (stats[sl, None, None, :] - refstats[nb]).abs()
            scale = 160. + stats[sl, None, None, 1] + refstats[nb][:, :, :, 1]
            time = delta[:, :, :, 0] / scale
            calibrated = sim - .5*(peak.mean(1)[:, None, None] + reverse[nb].mean(3))
            # A similarity edge receives support from agreement on the product and on dates.
            edge = 16 * calibrated + probs.clamp(min=1.e-10).log() - .8 * time.clamp(max=5)
            pick = edge.argmax(2, keepdim=True)
            def selected(a):
                return a.gather(2, pick).squeeze(2)
            choices.append(selected(nb))
            rec = [probs[:, :, 0], probs.sum(2), selected(probs),
                   selected(sim), selected(sim) - peak[:, :1], selected(calibrated),
                   selected(sim - reverse[nb, 0]), selected(edge),
                   torch.logsumexp(edge, 2), selected(time),
                   selected(delta[:, :, :, 1] / scale)]
            rec += [selected(delta[:, :, :, k]) for k in (0, 2, 3, 4, 5)]
            rec += [sim[:, :, 0], calibrated[:, :, 0], time[:, :, 0]]
            output.append(torch.stack(rec, 2).cpu().numpy())
        save_array(args.cache / (name + ".neighbors.npy"), np.concatenate(output))
        print("Computing review agreement", name, flush=True)
        details(args, j, pools, torch.cat(choices))


if __name__ == "__main__":
    main()
