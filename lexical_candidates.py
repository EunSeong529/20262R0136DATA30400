"""Generate field-aware candidates and sparse features using only local course files."""

import argparse
import gc
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from run_bm25 import BASE, load_records


def save_array(path, array):
    scratch = path.with_suffix(".part")
    with scratch.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    scratch.replace(path)


def bm25_tf(counts, b, k1=1.2):
    mat = counts.tocsr(copy=True)
    lengths = np.asarray(mat.sum(axis=1)).ravel()
    length_scale = k1 * (1 - b + b * lengths / max(lengths.mean(), 1))
    mat.data *= (1 + k1) / (mat.data + np.repeat(length_scale, np.diff(mat.indptr)))
    return mat


def best_matches(queries, docs, limit):
    """Score in bounded batches, retaining the highest scores and their catalog positions."""
    indices = np.empty((queries.shape[0], limit), dtype=np.int32)
    scores = np.empty_like(indices, dtype=np.float32)
    postings = docs.T.tocsr()
    for start in range(0, queries.shape[0], 128):
        stop = min(start + 128, queries.shape[0])
        block = (queries[start:stop] @ postings).toarray()
        cols = np.argpartition(block, -limit, axis=1)[:, -limit:]
        chosen = np.take_along_axis(block, cols, axis=1)
        order = np.lexsort((cols, -chosen), axis=1)
        indices[start:stop] = np.take_along_axis(cols, order, axis=1)
        scores[start:stop] = np.take_along_axis(chosen, order, axis=1)
    return indices, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    args = parser.parse_args()
    cache = args.cache
    cache.mkdir(parents=True, exist_ok=True)
    catalog = sorted(load_records(args.data_dir, "catalog.json"), key=lambda r: r["item_id"])
    rows = load_records(args.data_dir, "train_gold.json") + load_records(args.data_dir, "test_queries.json")
    vectorizer = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b",
                                 ngram_range=(1, 2), max_df=0.08, dtype=np.float32)
    print("Indexing metadata fields...", flush=True)
    all_terms = vectorizer.fit_transform(
        " ".join(r[f] for f in ("title", "store", "features", "description")) for r in catalog
    )
    freq = np.bincount(all_terms.indices, minlength=all_terms.shape[1])
    idf = np.log((len(catalog) + 1) / (freq + 0.5)).astype(np.float32)
    del freq
    titles = vectorizer.transform(r["title"] for r in catalog)
    brands = vectorizer.transform(r["store"] for r in catalog)
    fields = bm25_tf(all_terms, 0.35) + 1.7 * bm25_tf(titles, 0.25) + 1.6 * bm25_tf(brands, 0)
    for name, values in (("all", all_terms), ("title", titles), ("store", brands)):
        matrix = values.tocsr(copy=True)
        matrix.data.fill(1)
        sparse.save_npz(cache / (name + ".npz"), matrix, compressed=False)
    del titles, brands, all_terms
    gc.collect()
    print("Scoring separate votes from five reviews...", flush=True)
    votes = None
    for i in range(5):
        counts = vectorizer.transform(row["reviews"][i]["text"] for row in rows)
        counts.data.fill(1)
        votes = counts if votes is None else votes + counts
    del counts, vectorizer, rows, catalog
    gc.collect()
    sparse.save_npz(cache / "votes.npz", votes, compressed=False)
    save_array(cache / "idf.npy", idf)
    queries = votes.copy()
    queries.data = np.power(queries.data, 1.4) * idf[queries.indices]
    indices, scores = best_matches(queries, fields, 100)
    save_array(cache / "lexical_ids.npy", indices)
    save_array(cache / "lexical_scores.npy", scores)
    print("Lexical candidates complete", flush=True)


if __name__ == "__main__":
    main()
