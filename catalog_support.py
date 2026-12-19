"""Candidate support from partial words, product codes, and separate reviewers."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
from functools import lru_cache
from pathlib import Path
import re
import unicodedata
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.ensemble import HistGradientBoostingClassifier
from run_bm25 import BASE, SEED, load_records
from evaluate_outputs import sha256_file

TOKEN = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")


@lru_cache(maxsize=200000)
def fragments(word):
    t = re.sub("[^a-z0-9]", "", word)
    if len(t) < 2 or t in ENGLISH_STOP_WORDS:
        return ()
    # Retain the exact token, including short model numbers. Longer words also
    # vote through matching four-character windows, including word boundaries.
    grams = ["="+t]
    if len(t) >= 4:
        s = "^"+t+"$"
        grams += [s[i:i+4] for i in range(len(s)-3)]
    if any(c.isdigit() for c in t):
        grams += ["#"+v for v in re.findall("[0-9]+",t) if len(v)>=2]
    return tuple(grams)


def analyze(text):
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii","ignore").decode()
    for word in TOKEN.findall(text):
        yield from fragments(word)


def build_index(data, folder):
    folder.mkdir(parents=True,exist_ok=True)
    sources = {name:sha256_file(data/(name+".json")) for name in ("catalog","train_gold","test_queries")}
    signature = "|".join(sources.values())+"|v1"
    stamp = folder/"index.signature"
    paths = [folder/(name+".npz") for name in ("full","headline","brand","reviews")]
    if (stamp.exists() and stamp.read_text()==signature and
            (folder/"kind.npy").is_file() and all(p.is_file() for p in paths)):
        return
    catalog = sorted(load_records(data,"catalog.json"), key=lambda r:r["item_id"])
    # The vocabulary and all IDF weights are determined by the catalog alone.
    vec = CountVectorizer(analyzer=analyze, binary=True, max_df=.15, dtype=np.float32)
    full = vec.fit_transform(" ".join(d[k] for k in ("title","store","features","description")) for d in catalog)
    fields = [full, vec.transform(d["title"] for d in catalog), vec.transform(d["store"] for d in catalog)]
    for name,mat in zip(paths,fields):
        mat.sort_indices()
        sparse.save_npz(name, mat, compressed=False)
    print("Indexed three catalog fields", full.shape, flush=True)
    del fields, catalog, full
    def texts():
        for name in ("train_gold","test_queries"):
            for record in load_records(data,name+".json"):
                for rv in record["reviews"]:
                    yield rv["text"]
    mat = vec.transform(texts())
    mat.sort_indices()
    sparse.save_npz(paths[-1],mat,compressed=False)
    np.save(folder/"kind.npy",np.array([2 if k.startswith("#") else 1 if k.startswith("=") else 0
                                      for k in vec.get_feature_names_out()], dtype=np.uint8))
    fragments.cache_clear()
    stamp.write_text(signature)
    print("Indexed review rows",mat.shape[0],flush=True)


class Support:
    def __init__(self, folder, cache):
        import torch
        from torch.nn.functional import normalize
        self.fields = [sparse.load_npz(folder/(key+".npz")) for key in ("full","headline","brand")]
        self.reviews = sparse.load_npz(folder/"reviews.npz")
        self.kind = np.load(folder/"kind.npy")
        n = self.fields[0].shape[0]
        freq = np.bincount(self.fields[0].indices, minlength=len(self.kind))
        self.idf = np.log((n+1.)/(freq+.5)).astype("f")
        self.norms = [np.sqrt(np.asarray(m @ (self.idf**2)).ravel()+1.) for m in self.fields]
        def tensor(name):
            return torch.from_numpy(np.load(cache/(name+".npy"))).cuda()
        self.vec = torch.cat([tensor("train_gold"), tensor("test_queries")])
        self.docs = []
        for key in ("catalog","title_store"):
            x = tensor(key)
            self.docs.append((x, normalize(x-x.mean(0))))
        self.popcount = np.array([bin(i).count("1") for i in range(32)], dtype="f")

    def semantic(self, rows, pos, ids):
        import torch
        import torch.nn.functional as F
        # Relative support is measured across the reviews, independent of shortlist order.
        q = self.vec[rows][:,pos]
        centered = F.normalize(q-self.qcenter,dim=2)
        out = []
        idx = torch.as_tensor(ids,dtype=torch.long,device="cuda")
        for docs, norm in self.docs:
            for left,right in [(q,docs),(centered,norm)]:
                s = right[idx] @ left.transpose(1,2)
                out.extend([s.mean(2), s.amax(2), s.amin(2), s.std(2),
                            (s.sort(2).values[:,:,1:-1]).mean(2)])
        return torch.stack(out,dim=2).cpu().numpy()

    def match(self, idx, ids, cols, query, length):
        n, width = ids.shape
        size = ids.size
        repeated = np.repeat(np.arange(n),width)
        common = query[repeated].multiply(self.fields[idx][ids.ravel()]).tocsr()
        counts = np.diff(common.indptr)
        loc = np.repeat(np.arange(size),counts)
        active = np.flatnonzero(counts)
        def total(x):
            return np.bincount(loc, weights=x, minlength=size).astype("f")
        def peak(x):
            z = np.zeros(size, dtype="f")
            if len(active):
                z[active] = np.maximum.reduceat(x, common.indptr[active])
            return z
        bits = common.data.astype(np.int32)
        count = self.popcount[bits]
        wt = self.idf[common.indices]
        kind = self.kind[common.indices]
        docnorm = self.norms[idx][ids.ravel()]
        exact = wt*(kind==1)
        gram = wt*(kind==0)
        # Denominators penalize very long metadata and long, unfocused reviews.
        strength = total(wt**2)
        v = [docnorm, counts, strength/(docnorm*length[repeated]), strength/docnorm**2,
             total(exact*count), peak(exact*count), total(exact**2), total(wt*(kind==2)*count),
             total(gram*count), peak(gram*count), total(gram**2), total(wt**2*(count>=2)),
             total(wt**2*(count>=3)), peak(wt), peak(count)]
        coverage = np.stack([total(wt**2*((bits & (1<<j))!=0)) for j in range(cols)], axis=1)
        v.extend([(coverage>0).sum(1),coverage.max(1),coverage.min(1),coverage.std(1),
                  coverage.max(1)/docnorm**2])
        return np.stack(v, axis=1).reshape(n,width,-1).astype("f")

    def blocks(self, rows, pos, ids):
        # Encode review membership in five bits to share sparse intersections.
        for start in range(0,len(rows),96):
            sl = slice(start, start+96)
            r, c = rows[sl], ids[sl]
            query = sum(self.reviews[5*r+k]*(1<<i) for i,k in enumerate(pos)).tocsr()
            present = query.copy()
            present.data.fill(1.)
            length = np.sqrt(present @ (self.idf**2)+1.)
            columns = [self.semantic(r,pos,c)]
            for idx in range(3):
                columns.append(self.match(idx,c,len(pos),query,length))
            yield sl, np.concatenate(columns, axis=2)

    def train(self, rows, gold, pool, n_reviews):
        # All training rows come from the fit split. Draw distractors from its
        # label-blind retrieval pool, excluding the target from every negative.
        assert len(pool)==len(gold)==len(rows) and len(set(gold))==len(rows)
        # Fit the semantic reference point on precisely the same reviews as the
        # classifier. Evaluation and test inputs never enter this statistic.
        pos = np.arange(5)[-n_reviews:]
        self.qcenter = self.vec[rows][:, pos].mean((0, 1))
        keep = pool != gold[:,None]
        index = np.where(keep, np.arange(pool.shape[1]), pool.shape[1]).argsort(1)
        take = np.r_[0:16, 16:184:12]
        negatives = np.take_along_axis(pool,index[:,take],axis=1)
        assert not np.any(negatives==gold[:,None])
        ids = np.column_stack([gold,negatives])
        # Per-candidate features never access rank or column number.
        x = np.concatenate([arr for _,arr in self.blocks(rows, pos, ids)])
        target = (ids==gold[:,None])
        assert np.isfinite(x).all()
        sample = np.ones(ids.shape,dtype="f")
        sample[:,17:] = 12.
        self.model = HistGradientBoostingClassifier(max_iter=125,learning_rate=.08,max_leaf_nodes=19,
                         min_samples_leaf=90,l2_regularization=5.,early_stopping=False,random_state=SEED)
        self.model.fit(x.reshape(-1,x.shape[2]),target.ravel(),sample_weight=sample.ravel())
        print("Catalog classifier",n_reviews,"reviews",len(rows),"products",x.shape[-1],"features",flush=True)

    def predict(self, rows, pos, ids):
        scores = np.empty(ids.shape,dtype=np.float32)
        for sl,x in self.blocks(rows, pos, ids):
            scores[sl] = self.model.decision_function(x.reshape(-1,x.shape[2])).reshape(x.shape[:2])
            if sl.start % 4800 == 0:
                print("Catalog score",sl.start,"/",len(rows),flush=True)
        assert np.isfinite(scores).all()
        return scores


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",type=Path,default=BASE/"data")
    p.add_argument("--cache",type=Path,default=BASE/"outputs/rerank_cache")
    args=p.parse_args()
    build_index(args.data_dir,args.cache/"fragments")
