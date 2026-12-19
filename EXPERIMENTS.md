# Reproducing the experiment tables

Start with the [main run](README.md). Use the same checkout and environment
for the following optional commands. The scripts use paths relative to this
repository. Run the GPU stages sequentially.

## Public and development results

```bash
bash comparisons.sh
```

The main run already creates BM25, Multi-view, Linked and the subsequent
reference-based methods through the final ensemble. The comparison script
adds the frozen retriever, full-encoder learning-to-rank fine-tuning, reciprocal
rank fusion, field-aware reranking and the separate 64-candidate Listwise model.
It also runs the four Listwise feature ablations before the extended model.
The fine-tuned encoder serves as a comparison. The winning system uses
the frozen encoder and learns its own projections.

The command uses the original 18,000/2,000 product split and runs
`evaluate_outputs.py`. It then compares the generated prediction files to
the 16 submission records in `public_scores.csv`. Inspect these files under
`outputs/verified/analysis/`.

| File | Contents |
| --- | --- |
| `comparison_checks.csv` | Development Recall@10 and original public scores for byte-identical submissions |
| `comparison.json` | Paired gains and losses, Listwise ablations and earlier category analyses |
| `verification.json` | Prediction hashes and training input checks |

The leaderboard scores are historical observations. There is no local scoring
key for the test set. The original validation split is comparable through Linked.
Later methods use known product assignments as references for test inference,
so we use a separate refit for their comparison.

## Product refit and subgroup results

```bash
bash validation.sh
```

This optional run requires about 12 GB of additional storage for intermediate
features. The original development products and a separate set of 2,000
confirmation products are excluded from the fit. The scripts fit on the
remaining 16,000 products. They use the same confirmation products for
Catalog Support and the Contrastive Ensemble.

- The five-review setup provides no matching reference.
- In each three-review simulation, 1,000 of the 2,000 products have a labeled
  reference consisting of the two other reviews. The simulations use either a
  learned retriever or a simpler dense retriever. The three rotations are
  repeated measurements on the same products.
- The original checks verify the SHA-256 of a Windows split file.
  `subgroup_results.py --prepare-split` accepts an LF version only if changing
  its line endings to CRLF yields the identical reference hash. It preserves
  the IDs, their ordering and the original course files.

The final tables appear in `outputs/last_audit/confirmation/`. The file
`comparison.csv` contains paired differences and intervals from 20,000
product-level bootstrap draws. The file `rotations.csv` gives the counts per
trial. The file `subgroups.csv` breaks down the five-review results by length,
category size and their intersection. The console also prints recall after
standardizing the category-size distribution.

The reference five-review result was 1,445 hits for Catalog Support and
1,463 for the final ensemble. Of the 537 final misses, 144 targets were
outside the candidate set and 393 were ranked below ten. These are post-hoc
checks. The data had a prior development history, and the simulation does
not establish how many test products have a matching reference.

The audit scripts keep intermediate tables and any local case diagnostics
inside the ignored output directories. Only the code and the aggregate
Kaggle score records are needed in the repository.
