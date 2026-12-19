"""Compare review-group metadata even when there is no semantic reference edge."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from run_bm25 import SEED, load_records


def metadata(data_dir, name):
    rows = load_records(data_dir, name + ".json")
    values = np.array([[[r["timestamp"] / 86400000., np.log1p(r["helpful_vote"]),
                         float(r["verified_purchase"]), r["rating"], np.log1p(len(r["text"]))]
                        for r in group["reviews"]] for group in rows], dtype=np.float64)
    if values.shape != (len(rows), 5, 5) or not np.isfinite(values).all():
        raise ValueError("Unexpected review metadata")
    return values


def distance_features(left, right):
    """One row per pair of review groups. Use relative dates in days."""
    t, u = left[:, :, 0], right[:, :, 0]
    width = np.maximum(t.max(1), u.max(1)) - np.minimum(t.min(1), u.min(1))
    overlap = np.minimum(t.max(1), u.max(1)) - np.maximum(t.min(1), u.min(1))
    dt = np.abs(t[:, :, None] - u[:, None, :])
    gap = np.abs(t.mean(1) - u.mean(1))
    a, b = t.std(1), u.std(1)
    scale = a + b + 90.
    features = [gap, gap / scale, width, overlap / (width + 30.),
                np.abs(np.log((a + 30.) / (b + 30.))), (a + b) / (width + 90.),
                dt.min((1, 2)), dt.mean((1, 2)) / (width + 30.),
                dt.min(2).mean(1) / scale, dt.min(1).mean(1) / scale,
                np.abs(t.min(1) - u.min(1)) / scale, np.abs(t.max(1) - u.max(1)) / scale]
    for k in range(1, left.shape[2]):
        x, y = left[:, :, k], right[:, :, k]
        m, n = x.mean(1), y.mean(1)
        features.extend([np.abs(m - n), np.minimum(m, n), np.maximum(m, n),
                         np.abs(x.std(1) - y.std(1)), np.abs(x.max(1) - y.max(1))])
    return np.stack(features, axis=1).astype("f")


def fit(cache, reviews, y, valid, n_products):
    """Use only training products as positive pairs and retrieved distractors."""
    train = np.flatnonzero(~valid)
    lookup = np.full(n_products, -1, dtype=np.int32)
    lookup[y[train]] = train
    pool = np.load(cache / "train_gold.multi_ids.npy", mmap_mode="r")
    candidates = lookup[pool[train]]
    allowed = (candidates >= 0) & (candidates != train[:, None])
    i, j = np.where(allowed & (np.cumsum(allowed, axis=1) <= 12))
    src = np.r_[train, train[i]]
    dest = np.r_[train, candidates[i, j]]
    if np.any(valid[src] | valid[dest]):
        raise ValueError("Held-out product in the training pairs")
    inputs = []
    for rotation in range(3):
        positions = np.roll(np.arange(5), 2 * rotation)
        inputs.append(distance_features(reviews[src][:, positions[2:]], reviews[dest][:, positions[:2]]))
    labels = np.tile(src == dest, len(inputs))
    model = HistGradientBoostingClassifier(max_iter=90, learning_rate=.09, max_leaf_nodes=15,
                                           min_samples_leaf=90, l2_regularization=5.,
                                           early_stopping=False, random_state=SEED)
    model.fit(np.concatenate(inputs), labels)
    return model, np.log(len(i) / len(train))


def evidence(fitted, query, reference, ref_rows):
    """A log odds correction relative to the training base rate. Missing references get zero."""
    model, offset = fitted
    output = np.zeros(ref_rows.shape, dtype=np.float32)
    i, j = np.where(ref_rows >= 0)
    for start in range(0, len(i), 50000):
        a, b = i[start:start + 50000], j[start:start + 50000]
        features = distance_features(query[a], reference[ref_rows[a, b]])
        output[a, b] = model.decision_function(features) + offset
    return output
