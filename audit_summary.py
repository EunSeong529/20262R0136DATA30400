"""Aggregate paired product hits. This step reads no review text and fits no models."""
import csv
import json
import hashlib
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent / "outputs" / "holdout_audit"
N = 2000
DRAWS = 20000
SEED = 20261219
SPLIT_HASH = "6c57b9f25a7ab18404da38bc14f2965a3e82af72e0c1bfea7b42ce9996fb2285"
METHODS = ("bm25", "dense", "tuned", "fusion", "rerank", "multiview", "multi_oof", "listwise", "linked")
STAGES = ("base", "anchor", "calibrated", "competitive", "consistency")
GROUPS = ("old", "new")


def read(name):
    with np.load(OUT / (name + ".npz")) as f:
        data = dict(f)
    assert all(x.shape == (N,) and x.dtype == np.bool_ for x in data.values())
    return data


def save(name, records):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        for row in records:
            w.writerow({k: round(v, 6) if isinstance(v, (float, np.floating)) else v for k, v in row.items()})


def boot(rng, values, mask):
    # Each product contributes its sum of effects and its number of eligible rotations.
    # Sampling the histogram of these pairs exactly implements the product bootstrap.
    assert values.shape == mask.shape and len(values) == N
    totals = np.column_stack(((values * mask).sum(axis=1), mask.sum(axis=1)))
    bins, freq = np.unique(totals, axis=0, return_counts=True)
    draws = rng.multinomial(N, freq / N, size=DRAWS) @ bins
    return 100. * draws[:, 0] / draws[:, 1]


def ci(key, samples):
    lo, hi = np.quantile(samples, [.025, .975])
    return {key + "_lo": lo, key + "_hi": hi}


def compare(rng, family, data, first, second, subset="all"):
    out = dict(condition=family, subset=subset, baseline=first, method=second)
    simulations = {}
    for group in GROUPS:
        d = data[group]
        x, y = d[first], d[second]
        mask = np.ones_like(x) if subset == "all" else (d["available"] == (subset == "with_ref"))
        delta = y.astype(int) - x.astype(int)
        simulations[group] = boot(rng, delta, mask)
        info = dict(products=int(mask.any(1).sum()), observations=int(mask.sum()),
                    before_pct=100*x[mask].mean(), after_pct=100*y[mask].mean(),
                    gains=int((delta[mask] == 1).sum()), losses=int((delta[mask] == -1).sum()),
                    effect_pp=100*delta[mask].mean(), **ci("effect_pp", simulations[group]))
        out.update({group+"_"+k: v for k, v in info.items()})
    out["effect_change_pp"] = out["new_effect_pp"] - out["old_effect_pp"]
    out.update(ci("effect_change_pp", simulations["new"] - simulations["old"]))
    return out


def main():
    path = OUT / "bm25/split.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SPLIT_HASH
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    assert len(set(manifest["train_query_ids"]) | set(manifest["old"]) | set(manifest["new"])) == 20000
    assert set(manifest["train_sample"]) <= set(manifest["train_query_ids"])
    rng = np.random.default_rng(SEED)
    rows, comparisons, trials = [], [], []
    original = {name: read(name) for name in METHODS}
    assert all(np.array_equal(original["multiview"][g], original["multi_oof"][g]) for g in GROUPS)
    for name, d in original.items():
        samples = {k: boot(rng, v[:, None], np.ones((N,1), bool)) for k, v in d.items()}
        rows.append(dict(method=name, n=N, train_sample_pct=100*d["train_sample"].mean(),
                         old_pct=100*d["old"].mean(), new_pct=100*d["new"].mean(),
                         train_minus_new_pp=100*(d["train_sample"].mean() - d["new"].mean()),
                         **ci("train_minus_new_pp", samples["train_sample"] - samples["new"]),
                         new_minus_old_pp=100*(d["new"].mean() - d["old"].mean()),
                         **ci("new_minus_old_pp", samples["new"] - samples["old"])))
    full = {g: {k: v[g][:,None] for k,v in original.items()} for g in GROUPS}
    for x,y in [("bm25","dense"), ("dense","tuned"), ("dense","fusion"), ("dense","rerank"),
                ("rerank","multiview"), ("multiview","listwise"), ("listwise","linked")]:
        comparisons.append(compare(rng, "five", full, x, y))
    proxy_pools = {}
    for family in ("strict","reference","projected","cold5","cold3"):
        data = {}
        five = family in ("strict", "cold5")
        for g in GROUPS:
            group = [read(g+"_"+family)] if five else [read(f"{g}_{family}_{i}") for i in range(3)]
            for i, hit in enumerate(group):
                assert hit["available"].sum() == (0 if five else N//2)
                if family=="strict":
                    assert np.array_equal(hit["base"], original["linked"][g])
                a, b = hit["competitive"], hit["consistency"]
                trials.append(dict(condition=family, group=g, rotation=i+1, n=N,
                                   **{k: int(hit[k].sum()) for k in STAGES},
                                   gains=int((b & ~a).sum()), losses=int((a & ~b).sum()),
                                   delta_pp=100*(b.mean()-a.mean())))
            data[g] = {k: np.column_stack([h[k] for h in group]) for k in group[0]}
        if not five:
            proxy_pools[family] = data
        pairs = list(zip(STAGES, STAGES[1:])) + [("base","consistency"), ("calibrated","consistency")]
        if family.startswith("cold"):
            pairs = [("competitive", "consistency")]
        for subset in (["all"] if five else ["all","with_ref","without_ref"]):
            for x,y in pairs:
                comparisons.append(compare(rng, family, data, x, y, subset))
    save("methods.csv", rows)
    # Run this secondary ablation last to preserve the resamples for the main comparisons.
    for family in ("reference", "projected"):
        for x, y in [("base", "anchor90"), ("anchor90", "anchor")]:
            comparisons.append(compare(rng, family, proxy_pools[family], x, y))
    save("comparisons.csv", comparisons)
    save("rotations.csv", trials)
    for r in rows:
        print(r["method"], *(round(v,2) for v in list(r.values())[2:]))
    for r in comparisons:
        if r["subset"]=="all" or r["baseline"] in ("competitive","calibrated"):
            print(r["condition"], r["subset"], r["baseline"], r["method"],
                  *(round(r[key],3) for key in ("old_effect_pp", "new_before_pct","new_after_pct",
                  "new_gains", "new_losses", "new_effect_pp", "new_effect_pp_lo", "new_effect_pp_hi",
                  "effect_change_pp","effect_change_pp_lo","effect_change_pp_hi")))


if __name__ == "__main__":
    main()
