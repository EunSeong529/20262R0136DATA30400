"""Separate product split for a final, paired comparison against Adaptive."""
import argparse
import shutil
import numpy as np
from scipy import sparse
import holdout_audit as h
from run_bm25 import BASE, load_records, write_json
from evaluate_outputs import sha256_file

PREV = BASE / "outputs/holdout_audit"
ROOT = BASE / "outputs/confirmation"
CACHE = ROOT / "cache"
SEED = 20261221


def prepare():
    original = load_records(PREV / "bm25", "split.json")
    rows = load_records(h.DATA,"train_gold.json")
    q = [v["query_id"] for v in rows]
    item = {v["query_id"]: v["item_id"] for v in rows}
    assert len(item) == len(set(item.values())) == 20000
    excluded = set(original["old"] + original["new"] + original["train_sample"])
    pool = sorted(item[k] for k in q if k not in excluded)
    assert len(pool) == 14000
    rng = np.random.default_rng(SEED)
    held_items = set(rng.choice(pool, size=2000, replace=False))
    confirmation = {v for v in q if item[v] in held_items}
    old = set(original["old"])
    train = set(q) - old - confirmation
    assert not excluded & confirmation and len(train) == 16000
    res = dict(seed=SEED, group_by="item_id", old=original["old"],
               new=[v for v in q if v in confirmation],
               train_sample=original["train_sample"],
               train_query_ids=[v for v in q if v in train],
               validation_query_ids=[v for v in q if v not in train])
    folder = ROOT / "bm25"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "split.json"
    if path.exists():
        assert load_records(folder, path.name) == res
    else:
        write_json(path, res)
    print("Fixed split", sha256_file(path), "train",len(train),"confirmation",len(confirmation),flush=True)
    for key in ("catalog","test_queries","train_gold"):
        assert sha256_file(h.DATA / (key+".json")) == (h.SOURCE/(key+".sha256")).read_text().strip()
    sub = CACHE / "fit"
    sub.mkdir(parents=True, exist_ok=True)
    h.cache_inputs()
    _, y, valid, _ = h.split()
    for file in ("catalog.npy", "title_store.npy", "all.npz", "title.npz", "store.npz", "idf.npy"):
        shutil.copyfile(CACHE / file, sub / file)
    for name in ("train_gold", "lexical_ids", "lexical_scores"):
        np.save(sub / (name+".npy"), np.load(CACHE/(name+".npy"),mmap_mode="r")[:len(y)][~valid])
    sparse.save_npz(sub/"votes.npz",sparse.load_npz(CACHE/"votes.npz")[:len(y)][~valid],compressed=False)
    print("Prepared independent training inputs",flush=True)


def select_split():
    h.OUT = ROOT
    h.CACHE = CACHE


def baseline(families):
    import adaptive_audit as audit
    audit.OUT, audit.CACHE, audit.DEST = ROOT, CACHE, ROOT/"adaptive"
    audit.prepare(["new"], families, verify_previous=False)
    audit.pairs(["new"], families)


def proxy():
    baseline(("projected","reference"))


def strict():
    baseline(("strict",))


if __name__ == "__main__":
    select_split()
    stages = (prepare,h.multi,h.search,h.graphs,h.trees,h.late,h.neighbors,h.neural,proxy,strict)
    functions = {fn.__name__:fn for fn in stages}
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stages", nargs="+", choices=functions)
    for stage in p.parse_args().stages:
        print("Starting",stage,flush=True)
        functions[stage]()
        print("Finished",stage,flush=True)
