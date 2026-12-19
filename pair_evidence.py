"""Review-pair evidence for all known candidates, including missing graph edges."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import normalize
from review_links import load_views
from review_consistency import distance_features, metadata
from run_bm25 import SEED


class Pairs:
    def __init__(self, args, train):
        embeddings, _, words = load_views(args)
        meta = np.concatenate([metadata(args.data_dir, name) for name in ("train_gold", "test_queries")])
        self.meta = meta
        self.embeddings = embeddings.reshape(len(meta), 5, -1)
        self.center = torch.from_numpy(self.embeddings[train].mean((0, 1))).cuda()
        used = (train[:, None] * 5 + np.arange(5)).ravel()
        freq = np.bincount(words[used].indices, minlength=words.shape[1])
        words.data = (np.log((len(used)+1)/(freq[words.indices]+1)) ** 2).astype("f")
        self.words = words

    def view(self, rows, pos):
        take = rows[:, None]*5 + np.asarray(pos)
        bow = sum(self.words[part] for part in take.T).tocsr()
        bow.data = np.sqrt(bow.data)
        normalize(bow, copy=False)
        bow.sort_indices()
        vec = torch.from_numpy(self.embeddings[rows][:, pos]).cuda()
        mean = F.normalize(vec.mean(1)-self.center)
        return self.meta[rows][:, pos], vec, F.normalize(vec-self.center), mean, bow

    @staticmethod
    def features(q, r, i, j):
        a, b = q[0][i], r[0][j]
        parts = [distance_features(a, b)]
        x, y = torch.from_numpy(i).cuda(), torch.from_numpy(j).cuda()
        sem = [(q[3][x]*r[3][y]).sum(1)]
        for k in (1, 2):
            sim = q[k][x] @ r[k][y].transpose(1,2)
            sem.extend([sim.mean((1,2)), sim.amax((1,2)), sim.amin((1,2)), sim.std((1,2)),
                        sim.amax(1).mean(1), sim.amax(2).mean(1), sim.amax(1).amin(1),
                        sim.amax(2).amin(1), sim.mean(2).std(1), sim.mean(1).std(1)])
        parts.append(torch.stack(sem, 1).cpu().numpy())
        # Sparse intersections of IDF-weighted word and bigram counts.
        shared = q[4][i].multiply(r[4][j]).tocsr()
        count = np.diff(shared.indptr)
        nonzero = np.flatnonzero(count)
        peak = np.zeros(len(i), dtype=np.float32)
        if len(nonzero):
            peak[nonzero] = np.maximum.reduceat(shared.data, shared.indptr[nonzero])
        parts.append(np.column_stack([count, np.asarray(shared.sum(1)).ravel(), peak,
                                      np.diff(q[4].indptr)[i], np.diff(r[4].indptr)[j]]).astype("f"))
        return np.concatenate(parts, axis=1)

    @torch.inference_mode()
    def fit(self, train, candidates, y, n):
        # Select at most 12 high-ranked wrong products with real training references.
        lookup = np.full(n, -1, dtype=np.int32)
        lookup[y[train]] = np.arange(len(train))
        alt = lookup[candidates]
        possible = (alt >= 0) & (alt != np.arange(len(train))[:, None])
        i, j = np.where(possible & (possible.cumsum(1) <= 12))
        src = np.r_[np.arange(len(train)), i]
        dest = np.r_[np.arange(len(train)), alt[i, j]]
        assert len(candidates) == len(train) and (dest >= 0).all()
        self.offset = np.log(len(i) / len(train))
        blocks = []
        for t in range(3):
            pos = np.roll(np.arange(5), 2*t)
            q, r = self.view(train, pos[2:]), self.view(train, pos[:2])
            for k in range(0, len(src), 8192):
                sl = slice(k, k+8192)
                blocks.append(self.features(q, r, src[sl], dest[sl]))
            print("Pair training views", t+1, flush=True)
        self.model = HistGradientBoostingClassifier(max_iter=110, learning_rate=.09, max_leaf_nodes=19,
                        min_samples_leaf=90, l2_regularization=5., early_stopping=False, random_state=SEED)
        self.model.fit(np.concatenate(blocks), np.tile(src == dest, 3))
        print("Pair fit complete", len(train), "products", flush=True)

    @torch.inference_mode()
    def score(self, d, rows, library, y, n, pos=None):
        lookup = np.full(n, -1, dtype=np.int32)
        lookup[y[library]] = np.arange(len(library))
        refs = lookup[np.hstack([d["ids"], d["extra"]])]
        assert np.array_equal(refs[:, :d["ids"].shape[1]]>=0, d["known"])
        i, j = np.where(refs>=0)
        dest = refs[i, j].astype(np.int64)
        result = np.zeros(refs.shape, dtype=np.float64)
        if pos is None:
            views = [(np.roll(np.arange(5), t)[2:], np.roll(np.arange(5), 2*t)[:2]) for t in range(5)]
        else:
            views = [(pos[2:], pos[:2])]
        for group, (left, right) in enumerate(views):
            q, r = self.view(rows, left), self.view(library, right)
            for k in range(0, len(i), 8192):
                sl = slice(k, k+8192)
                feat = self.features(q, r, i[sl], dest[sl])
                result[i[sl], j[sl]] += self.model.decision_function(feat) + self.offset
            if len(views)>1:
                print("Scored pair views", group+1, flush=True)
        return result / len(views)
