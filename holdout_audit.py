"""Post-hoc product holdout. Refit once, then score old and new products with fixed settings."""
import argparse
import gc
import os
import shutil

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from run_bm25 import BASE, SEED, load_records, write_json
from evaluate_outputs import sha256_file
import numpy as np

DATA = BASE / "data"
REF = BASE / "outputs" / "verified"
SOURCE = BASE / "outputs" / "rerank_cache"
OUT = BASE / "outputs" / "holdout_audit"
CACHE = OUT / "cache"
SPLIT_SEED = 20261218
SIZE = 2000


def prepare():
    rows = load_records(DATA, "train_gold.json")
    orig = load_records(REF / "bm25", "split.json")
    queries = [r["query_id"] for r in rows]
    product = {r["query_id"]: r["item_id"] for r in rows}
    old = set(orig["validation_query_ids"])
    used = set(orig["train_query_ids"])
    assert len(product) == len(set(product.values())) == len(rows) == 20000
    assert len(old) == SIZE and len(used) == 18000 and not old & used and old | used == set(queries)
    rng = np.random.default_rng(SPLIT_SEED)
    chosen = set(rng.choice(sorted(product[q] for q in used), SIZE, replace=False))
    new = {q for q in queries if product[q] in chosen}
    train = used - new
    assert not new & old and len(new) == SIZE and len(train) == 16000
    control = set(rng.choice(sorted(train), SIZE, replace=False))
    manifest = dict(seed=SPLIT_SEED, group_by="item_id",
                    train_query_ids=[q for q in queries if q in train],
                    validation_query_ids=[q for q in queries if q not in train],
                    old=[q for q in queries if q in old], new=[q for q in queries if q in new],
                    train_sample=[q for q in queries if q in control])
    for k in ["train_gold", "test_queries", "catalog"]:
        if sha256_file(DATA / (k+".json")) != (SOURCE / (k+".sha256")).read_text().strip():
            raise ValueError("Data fingerprint differs")
    (OUT / "bm25").mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    path = OUT / "bm25" / "split.json"
    if path.exists():
        assert load_records(path.parent, path.name) == manifest
    else:
        write_json(path, manifest)
    print("Original untouched products", len(set(queries) - old - used))
    print("Fit, old tuning, new audit:", len(train),len(old),len(new), "overlap", len(old & new))
    print("Split SHA256",sha256_file(path))


def split():
    from multiview import split_info
    items, y, valid, _ = split_info(DATA, OUT)
    manifest = load_records(OUT / "bm25", "split.json")
    qids = [r["query_id"] for r in load_records(DATA, "train_gold.json")]
    groups = {k: np.flatnonzero(np.isin(qids, manifest[k])) for k in ["old", "new", "train_sample"]}
    assert np.array_equal(np.sort(np.r_[groups["old"], groups["new"]]), np.flatnonzero(valid))
    return items, y, valid, groups


def cache_inputs():
    for name in ("catalog.npy", "train_gold.npy", "test_queries.npy", "title_store.npy", "lexical_ids.npy",
                 "lexical_scores.npy", "idf.npy", "all.npz", "title.npz", "store.npz", "votes.npz",
                 "train_gold.tokens.npy", "catalog.tokens.npy"):
        if not (CACHE / name).exists():
            shutil.copyfile(SOURCE / name, CACHE / name)


def record(name, groups, hits):
    assert len(hits) == 20000
    data = {key: hits[rows].astype(bool) for key, rows in groups.items()}
    np.savez(OUT / (name + ".npz"), **data)
    print(name, {k: int(v.sum()) for k, v in data.items()}, flush=True)


def baseline():
    from run_bm25 import build_index, best_indices
    from fuse_ranks import fuse
    from run_reranker import fit_ranker, predict, sorted_predictions
    from scipy.sparse import load_npz, save_npz
    import torch
    import torch.nn.functional as F
    from run_dense import setup
    setup()
    items, y, valid, groups = split()
    cache_inputs()
    docs = sorted(load_records(DATA, "catalog.json"), key=lambda r: r["item_id"])
    train = load_records(DATA, "train_gold.json")
    print("BM25 and frozen dense evaluation", flush=True)
    vec, index = build_index(docs)
    query = F.normalize(torch.from_numpy(np.load(CACHE / "train_gold.npy")).mean(1))
    products = torch.from_numpy(np.load(CACHE / "catalog.npy"))
    hit = {k: np.zeros(len(y), dtype=bool) for k in ("bm25", "dense", "fusion")}
    selected = np.sort(np.concatenate(list(groups.values())))
    for start in range(0, len(selected), 64):
        rows = selected[start:start+64]
        terms = vec.transform(" ".join(v["text"] for v in train[i]["reviews"]) for i in rows)
        terms.data.fill(1)
        lexical = (terms @ index).toarray()
        sim = (query[rows] @ products.T).numpy()
        for j, i in enumerate(rows):
            left, right = best_indices(lexical[j], 100), best_indices(sim[j], 100)
            hit["bm25"][i] = y[i] in left[:10]
            hit["dense"][i] = y[i] in right[:10]
            hit["fusion"][i] = y[i] in fuse(left, right)[:10]
    for name, data in hit.items():
        record(name, groups, data)
    del vec, index, train, docs, products, query
    gc.collect()
    # Training aggregates cannot see either evaluation pool.
    from rerank_features import compute_features
    sub = CACHE / "fit"
    sub.mkdir(exist_ok=True)
    for name in ("catalog.npy", "title_store.npy", "all.npz", "title.npz", "store.npz", "idf.npy"):
        shutil.copyfile(CACHE / name, sub / name)
    for name in ("train_gold", "lexical_ids", "lexical_scores"):
        np.save(sub / (name+".npy"), np.load(CACHE / (name+".npy"), mmap_mode="r")[:len(y)][~valid])
    save_npz(sub / "votes.npz", load_npz(CACHE / "votes.npz")[:len(y)][~valid], compressed=False)
    compute_features(sub, "train_gold", 0)
    fit_ids = np.load(sub / "train_gold.candidates.npy")
    fit_x = np.load(sub / "train_gold.features.npy", mmap_mode="r")
    model = fit_ranker(fit_ids, fit_x, y[~valid], np.ones(len(fit_ids),dtype=bool))
    idx = np.load(SOURCE / "train_gold.candidates.npy")
    val_x = np.load(SOURCE / "train_gold.features.npy", mmap_mode="r")
    positions = np.cumsum(~valid)-1
    correct = np.zeros(len(y), dtype=bool)
    for key, rows in groups.items():
        ii = positions[rows] if key == "train_sample" else rows
        ids, features = (fit_ids, fit_x) if key == "train_sample" else (idx, val_x)
        scores = predict(model, features[ii], ids[ii])
        ranked = sorted_predictions(scores, ids[ii])
        correct[rows] = (ranked[:, :10] == y[rows, None]).any(1)
    record("rerank", groups, correct)


def make_edges(views, classifier, query_rows, ref_rows, query_pos, ref_pos):
    from review_links import groups, links
    from link_features import csr
    q = groups(query_rows, query_pos, *views)
    r = groups(ref_rows, ref_pos, *views)
    def weights(a, b):
        ids, features = links(a, b)
        return csr(ids, np.exp(1.5 * classifier(features)), len(b[0]))
    forward, reverse = weights(q, r), weights(r, q)
    mutual = forward.multiply(reverse.T).sqrt()
    return (mutual + .05 * forward).tocsr(), (mutual.T + .05 * reverse).tocsr()


def graphs():
    from scipy import sparse
    from run_dense import setup
    from review_links import fit_associations, load_views
    setup()
    _, y, valid, groups = split()
    fit = np.flatnonzero(~valid)
    views = load_views(argparse.Namespace(cache=CACHE, data_dir=DATA))
    # Recalculate all vocabulary frequencies exclusively on the fitting rows.
    words = views[2]
    indices = (fit[:, None] * 5 + np.arange(5)).ravel()
    freq = np.bincount(words[indices].indices, minlength=words.shape[1])
    words.data = (np.log((len(indices)+1)/(freq[words.indices]+1)) ** 2).astype("f")
    model = fit_associations(views, valid)
    ref = np.arange(len(y), len(views[1])//5)
    for side in ["new", "old"]:
        rows = groups[side]
        for trial in range(3):
            chosen = np.random.default_rng(SEED+trial).permutation(rows)[:SIZE//2]
            library = np.r_[fit, chosen]
            pos = np.roll(np.arange(5), 2*trial)
            edge, _ = make_edges(views, model, rows, library, pos[2:], pos[:2])
            sparse.save_npz(CACHE / f"{side}_rotation{trial}.npz", edge)
            print("Matched disjoint reviews", side, trial+1, flush=True)
        edge, _ = make_edges(views, model, rows, fit, range(5), range(5))
        sparse.save_npz(CACHE / f"{side}_strict.npz", edge)
        print("Matched full reviews", side, flush=True)
    for tag, rows in [("fit", fit), ("joint", np.arange(len(y)))]:
        edge, _ = make_edges(views, model, rows, ref, range(5), range(5))
        sparse.save_npz(CACHE / f"{tag}_unlabeled.npz", edge)
        print("Matched against unlabeled pool", tag, flush=True)


def multi():
    import multiview
    import torch
    from scipy import sparse
    from run_dense import setup
    setup()
    items, y, valid, groups = split()
    fit = CACHE / "fit"
    # Build training features, including all reverse statistics, with the 4k queries removed.
    train = np.flatnonzero(~valid)
    mask = np.zeros(len(train), dtype=bool)
    multiview.semantic(fit, "train_gold", y[train], mask)
    multiview.lexical(fit, "train_gold", 0)
    print("Independent training features ready", flush=True)
    torch.cuda.empty_cache()
    # At inference, unlabeled query inputs can compete with one another.
    multiview.semantic(CACHE, "train_gold", y, valid)
    multiview.lexical(CACHE, "train_gold", 0)
    for suffix in ("multi_ids", "multi_features"):
        name = f"train_gold.{suffix}.npy"
        dest = np.load(CACHE / name, mmap_mode="r+")
        src = np.load(fit / name, mmap_mode="r")
        for start in range(0,len(train),512):
            sl = slice(start,start+512)
            dest[train[sl]] = src[sl]
        dest.flush()
        del src, dest
    print("Inference features ready", flush=True)
    # The competition's unlabeled pool is only used as an auxiliary feature source.
    shutil.copyfile(CACHE / "test_queries.npy", fit / "test_queries.npy")
    for name in ["lexical_ids.npy", "lexical_scores.npy"]:
        data = np.load(CACHE / name)
        np.save(fit / name, np.concatenate([data[train],data[len(y):]]))
    votes = sparse.load_npz(CACHE / "votes.npz")
    sparse.save_npz(fit / "votes.npz", sparse.vstack([votes[train],votes[len(y):]], format="csr"), compressed=False)
    multiview.semantic(fit, "test_queries", y[train], mask)
    multiview.lexical(fit, "test_queries", len(train))
    shutil.copyfile(fit / "test_queries.multi_ids.npy", CACHE / "test_queries.multi_ids.npy")
    print("Unlabeled features ready", flush=True)


def projected_search(y, valid, trial, n):
    import torch
    from reference_stress import features
    from run_listwise import normalize, train_one, predict
    from run_multiview import adjust
    tr = np.flatnonzero(~valid)
    ids, inputs, prior = features(CACHE / "fit", y[tr], np.zeros(len(tr), dtype=bool), trial)
    x, base = inputs.clone(), prior.clone()
    del inputs, prior
    std, mu = torch.std_mean(x.flatten(0, 1), dim=0, unbiased=False)
    x, stats = normalize(x, (mu, std.clamp(min=1.e-5)))
    match = ids == y[tr, None]
    target = torch.as_tensor(match.argmax(1), device="cuda", dtype=torch.long)
    used = torch.as_tensor(np.flatnonzero(match.any(1)), device="cuda")
    nets = [train_one(seed, x, base, used, target, None, False, average_from=3) for seed in (SEED, SEED+1)]
    logits = np.mean([predict(net, x, base) for net in nets], axis=0)
    del x, base
    torch.cuda.empty_cache()
    all_ids, all_inputs, all_prior = features(CACHE, y, valid, trial, training_center=True)
    test_x, _ = normalize(all_inputs[valid].clone(), stats)
    test_z = np.mean([predict(net, test_x, all_prior[valid]) for net in nets], axis=0)
    z = np.empty(all_ids.shape, dtype="f")
    all_ids[tr] = ids
    z[tr], z[valid] = logits, test_z
    return all_ids, adjust(z, all_ids, n).astype("f")


def search():
    from run_dense import setup
    import torch
    import torch.nn.functional as F
    setup()
    items, y, valid, groups = split()
    for trial in range(3):
        file = CACHE / f"proxy{trial}.npz"
        if file.exists():
            continue
        ids, scores = projected_search(y, valid, trial, len(items))
        torch.cuda.empty_cache()
        out = {}
        reviews = np.load(CACHE / "train_gold.npy", mmap_mode="r")
        docs = torch.from_numpy(np.load(CACHE / "catalog.npy")).cuda()
        titles = torch.from_numpy(np.load(CACHE / "title_store.npy")).cuda()
        docs = F.normalize(docs + .5*titles)
        docs = F.normalize(docs - docs.mean(0))
        pos = np.roll(np.arange(5), 2*trial)[2:]
        for tag in ("old", "new"):
            rows = groups[tag]
            out[tag+"_projected_ids"] = ids[rows]
            out[tag+"_projected_logits"] = scores[rows]
            q = F.normalize(torch.from_numpy(reviews[rows][:,pos]).cuda().mean(1))
            sim = F.normalize(q-q.mean(0)) @ docs.T
            z, x = (45. * (sim - .55*sim.topk(10,dim=0).values.mean(0))).topk(128,1)
            out[tag+"_reference_ids"] = x.cpu().numpy()
            out[tag+"_reference_logits"] = z.cpu().numpy()
            del sim
        del docs, titles
        np.savez(file, **out)
        print("Built two retrieval models for rotation", trial+1, flush=True)


def compare_references(model, source, rows, library, positions, edge, ids, z, y, n):
    from review_consistency import evidence
    from review_links import anchor_adjust
    from run_consistency import calibrated_evidence
    from run_competitive import rank
    from run_calibrated import calibrate
    from run_reranker import sorted_predictions
    from link_features import select
    from scipy import sparse
    lookup = np.full(n, -1, dtype=np.int32)
    lookup[y[library]] = np.arange(len(library))
    indices = lookup[ids]
    known = indices >= 0
    ref_rows = np.where(known, library[indices.clip(min=0)], -1)
    graph = sparse.load_npz(CACHE / edge)
    assert graph.shape == (len(rows),len(library))
    strength = np.where(known, select(graph,indices.clip(min=0)),0.)
    best = y[library[np.asarray(graph.argmax(axis=1)).ravel()]]
    peak = graph.max(axis=1).toarray().ravel()
    inputs = ids, z, known, strength, best, peak
    if positions is None:
        assert not np.intersect1d(library, rows).size
        odds = np.zeros(ids.shape, dtype=np.float64)
        for i in range(5):
            qp = np.roll(np.arange(5), i)[2:]
            rp = np.roll(np.arange(5), 2*i)[:2]
            odds += evidence(model, source[rows][:,qp], source[:,rp], ref_rows)
        odds /= 5.
    else:
        qp, rp = positions[2:], positions[:2]
        assert not np.intersect1d(qp, rp).size
        odds = evidence(model, source[rows][:,qp], source[:,rp], ref_rows)
    competitive, recovered = rank(*inputs)
    consistency, revised = rank(*inputs, correction=calibrated_evidence(odds))
    assert np.array_equal(recovered, revised)
    ranked = {"base": sorted_predictions(z,ids),
              "anchor": sorted_predictions(z+np.where(known,anchor_adjust(strength),0.), ids),
              "calibrated": calibrate(*inputs)[0], "competitive": competitive,
              "consistency": consistency}
    if positions is not None:
        # Anchored used 18k of 20k references. Replay that 90% lookup on a fixed graph.
        # Keep 90% of each stratum, independent of the hit indicators.
        kept = np.zeros(len(library), dtype=bool)
        rng = np.random.default_rng(SPLIT_SEED + 1)
        boundary = len(library) - SIZE // 2
        for block in (np.arange(boundary), np.arange(boundary, len(library))):
            kept[rng.permutation(block)[:len(block) * 9 // 10]] = True
        partial = known & kept[indices.clip(min=0)]
        ranked["anchor90"] = sorted_predictions(z + np.where(partial, anchor_adjust(strength), 0.), ids)
    # Score the query-to-product mapping after predictions. In the proxy, a separate
    # pair of reviews for some products carries a label in the reference library.
    hits = {key: (v[:, :10] == y[rows,None]).any(1) for key, v in ranked.items()}
    hits["available"] = np.isin(rows, library)
    return hits


def references():
    from review_consistency import metadata, fit
    items, y, valid, groups = split()
    source = metadata(DATA, "train_gold")
    tr = np.flatnonzero(~valid)
    fitted = fit(CACHE/"fit", source[tr], y[tr], np.zeros(len(tr),dtype=bool), len(items))
    for tag in ("old","new"):
        rows = groups[tag]
        for i in range(3):
            with np.load(CACHE / f"proxy{i}.npz") as d:
                positions = np.roll(np.arange(5), 2*i)
                ref = np.random.default_rng(SEED+i).permutation(rows)[:SIZE//2]
                library = np.r_[tr,ref]
                for name in ("reference","projected"):
                    result = compare_references(fitted,source,rows,library,positions,
                            f"{tag}_rotation{i}.npz",d[tag+"_"+name+"_ids"],d[tag+"_"+name+"_logits"],y,len(items))
                    np.savez(OUT/f"{tag}_{name}_{i}.npz",**result)
                    print(tag,name,i+1,{k:int(v.sum()) for k,v in result.items()},flush=True)
        if (CACHE / "linked_full.npz").exists():
            with np.load(CACHE / "linked_full.npz") as d:
                result = compare_references(fitted,source,rows,tr,None,f"{tag}_strict.npz",
                                            d["ids"][rows],d["logits"][rows],y,len(items))
                np.savez(OUT/f"{tag}_strict.npz",**result)
                print(tag,"strict",{k:int(v.sum()) for k,v in result.items()},flush=True)


def trees():
    from run_reranker import predict, sorted_predictions
    from run_multiview import adjust, score_validation
    from lexical_candidates import save_array
    items, y, valid, groups = split()
    model, _, _ = score_validation(CACHE, items, y, valid)
    candidates = np.load(CACHE/"train_gold.multi_ids.npy")
    logits = np.load(CACHE/"multi_validation_pool.npy")
    features = np.load(CACHE/"train_gold.multi_features.npy", mmap_mode="r")
    scores = adjust(logits, candidates, len(items))
    scores[~valid] = adjust(logits[~valid], candidates[~valid],len(items))
    mask = (sorted_predictions(scores,candidates)[:,:10] == y[:,None]).any(1)
    record("multi_oof",groups,mask)
    # Use the final tree model on the sampled training rows for the in-sample gap.
    train = np.flatnonzero(~valid)
    fit_logits = predict(model, features[train], candidates[train])
    scores[train] = adjust(fit_logits, candidates[train],len(items))
    record("multiview",groups,(sorted_predictions(scores,candidates)[:,:10] == y[:,None]).any(1))
    test = np.load(CACHE/"test_queries.multi_ids.npy")
    f = np.load(CACHE/"fit"/"test_queries.multi_features.npy",mmap_mode="r")
    save_array(CACHE/"multi_test_pool.npy", predict(model, f, test))
    print("Scored unlabeled reference group candidates",flush=True)


def tuned():
    import torch
    from run_dense import setup, product_text, load_encoder, encode, query_vectors, PRODUCT_LENGTH
    setup()
    items, y, valid, groups = split()
    checkpoint = OUT / "ranker"
    info = load_records(checkpoint, "training.json")
    assert info["split_sha256"] == sha256_file(OUT / "bm25" / "split.json")
    assert info["queries"] == int((~valid).sum()) == 16000
    tokenizer, encoder = load_encoder(checkpoint / "checkpoint")
    encoder.eval()
    catalog = sorted(load_records(DATA, "catalog.json"),key=lambda r:r["item_id"])
    queries = load_records(DATA, "train_gold.json")
    correct = np.zeros(len(y),dtype=bool)
    selected = np.sort(np.concatenate(list(groups.values())))
    with torch.inference_mode():
        encoded = []
        for start in range(0,len(items),32):
            batch = [product_text(r) for r in catalog[start:start+32]]
            encoded.append(encode(batch, tokenizer, encoder, PRODUCT_LENGTH))
            if start % 12800 == 0:
                print("Encoding catalog", start, flush=True)
        vectors = torch.cat(encoded)
        for start in range(0,len(selected),8):
            indices = selected[start:start+8]
            q = query_vectors([queries[j] for j in indices],tokenizer,encoder)
            scores = (q @ vectors.T).cpu().numpy()
            for row, j in enumerate(indices):
                from run_bm25 import best_indices
                correct[j] = y[j] in best_indices(scores[row], 10)
    record("tuned",groups,correct)


def late():
    import torch
    from run_dense import setup
    from late_interaction import maxsim
    setup()
    maxsim(CACHE, "train_gold", torch.from_numpy(np.load(CACHE / "catalog.tokens.npy")).cuda())


def neighbors():
    from neighbor_features import compute_neighbors, query_info
    from run_dense import setup
    from scipy import sparse
    from link_features import references as ref_logits, features as path_features
    setup()
    items, y, valid, groups = split()
    fit = CACHE / "fit"
    train = np.flatnonzero(~valid)
    shutil.copyfile(CACHE / "multi_test_pool.npy", fit / "multi_test_pool.npy")
    for cache, rows in [(fit, train), (CACHE, None)]:
        args = argparse.Namespace(cache=cache, data_dir=DATA)
        pools = [query_info(args, "train_gold", rows), query_info(args, "test_queries")]
        compute_neighbors(args, pools, (0,))
    for name in ("neighbors", "details"):
        file = "train_gold." + name + ".npy"
        x = np.load(CACHE / file, mmap_mode="r+")
        x[train] = np.load(fit / file, mmap_mode="r")
        x.flush()
        del x
    ref, z = ref_logits(CACHE, "test", len(items))
    ids = np.load(CACHE / "train_gold.multi_ids.npy")
    values = path_features(sparse.load_npz(CACHE / "joint_unlabeled.npz"), ref, z, ids, len(items))
    values[train] = path_features(sparse.load_npz(CACHE / "fit_unlabeled.npz"), ref, z, ids[train], len(items))
    np.save(CACHE / "train_gold.paths.npy", values)
    print("Saved training and inference features", flush=True)


def neural():
    import torch
    from run_listwise import inputs, normalize, train_one, predict, SEEDS, CORRECTION, WIDTH
    from run_linked import EXTRA, WIDTH as LINK_WIDTH
    from run_reranker import sorted_predictions
    from run_dense import setup
    setup()
    items, y, valid, groups = split()
    train = torch.as_tensor(np.flatnonzero(~valid), device="cuda")
    for name, width, extra, avg in [("listwise", WIDTH, EXTRA[:-1], None), ("linked", LINK_WIDTH, EXTRA, 3)]:
        ids, prior, x = inputs(CACHE, "train_gold", len(items), extra, width, fit_rows=~valid)
        ids = ids[:, :width]
        std, mu = torch.std_mean(x[train].flatten(0, 1), dim=0, unbiased=False)
        x, _ = normalize(x, (mu, std.clamp(min=1.e-5)))
        match = ids == y[:, None]
        target = torch.as_tensor(np.where((~valid) & match.any(1), match.argmax(1), -1),
                                 device="cuda", dtype=torch.long)
        used = train[target[train] >= 0]
        print(name, "fitting on", len(used), "shortlists", flush=True)
        pred = []
        for seed in SEEDS:
            model = train_one(seed, x, prior, used, target, None, False, average_from=avg)
            pred.append(predict(model, x, prior))
        base = prior.cpu().numpy()
        scores = base + CORRECTION * (np.mean(pred, axis=0) - base)
        record(name, groups, (sorted_predictions(scores, ids)[:, :10] == y[:, None]).any(1))
        if name == "linked":
            np.savez(CACHE / "linked_full.npz", ids=ids, logits=scores)
        del x, prior, model
        torch.cuda.empty_cache()


def cold():
    """Sensitivity check with no held-out catalog items even in negative mining.

    Fixed retrieval isolates the reference correction from a trained shortlist.
    The association graphs come from the same training-only review-pair fit.
    """
    import torch
    import torch.nn.functional as F
    from run_dense import setup
    from review_consistency import metadata, fit
    setup()
    items, y, valid, groups = split()
    tr = np.flatnonzero(~valid)
    folder = CACHE / "cold"
    folder.mkdir(exist_ok=True)
    source = metadata(DATA, "train_gold")
    catalog = np.load(CACHE / "catalog.npy", mmap_mode="r")
    titles = np.load(CACHE / "title_store.npy", mmap_mode="r")
    reviews = np.load(CACHE / "train_gold.npy", mmap_mode="r")

    def vectors(rows):
        d = torch.from_numpy(catalog[rows] + .5 * titles[rows]).cuda()
        d = F.normalize(d)
        return F.normalize(d - d.mean(0))

    def queries(rows):
        q = F.normalize(torch.from_numpy(reviews[rows]).cuda().mean(1))
        return F.normalize(q - q.mean(0))

    docs = vectors(y[tr])
    mined = torch.cat([(q @ docs.T).topk(13, dim=1).indices for q in queries(tr).split(256)])
    pool = y[tr][mined.cpu().numpy()]
    assert np.isin(pool, y[tr]).all() and not np.isin(pool, y[valid]).any()
    np.save(folder / "train_gold.multi_ids.npy", pool)
    fitted = fit(folder, source[tr], y[tr], np.zeros(len(tr), dtype=bool), len(items))
    # Only after fitting, evaluate against the entire catalog.
    docs = vectors(slice(None))
    for tag in ("old", "new"):
        rows = groups[tag]
        sim = queries(rows) @ docs.T
        z, ids = (45. * (sim - .55*sim.topk(10, dim=0).values.mean(0))).topk(128, 1)
        hit = compare_references(fitted, source, rows, tr, None, f"{tag}_strict.npz",
                                 ids.cpu().numpy(), z.cpu().numpy(), y, len(items))
        np.savez(OUT / f"{tag}_cold5.npz", **hit)
        print(tag, "cold5", {k:int(v.sum()) for k,v in hit.items()}, flush=True)
        for i in range(3):
            ref = np.random.default_rng(SEED+i).permutation(rows)[:SIZE//2]
            with np.load(CACHE / f"proxy{i}.npz") as data:
                hit = compare_references(fitted, source, rows, np.r_[tr, ref], np.roll(np.arange(5), 2*i),
                          f"{tag}_rotation{i}.npz", data[tag+"_reference_ids"],
                          data[tag+"_reference_logits"], y, len(items))
            # The competing method has no consistency model and must stay identical.
            with np.load(OUT / f"{tag}_reference_{i}.npz") as original:
                assert np.array_equal(hit["competitive"], original["competitive"])
            np.savez(OUT / f"{tag}_cold3_{i}.npz", **hit)
            print(tag, "cold3", i+1, {k:int(v.sum()) for k,v in hit.items()}, flush=True)


if __name__ == "__main__":
    stages = (prepare, baseline, graphs, multi, search, trees, late, neighbors, neural, tuned, references, cold)
    commands = {fn.__name__: fn for fn in stages}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=commands)
    commands[parser.parse_args().stage]()
