"""Cache compact contextual tokens and compute bidirectional MaxSim features locally."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from run_dense import setup, load_encoder, product_text
from run_bm25 import BASE, load_records
from lexical_candidates import save_array

DIM, DOCS, QPER = 128, 48, 12


def tokenize(tokenizer, data, is_catalog):
    # Reserve the same space per review so a long review cannot consume the entire input.
    batches = []
    for start in range(0, len(data), 512):
        rows = data[start:start + 512]
        if is_catalog:
            texts = [product_text(row) for row in rows]
            ids = tokenizer(texts, padding="max_length", truncation=True, max_length=112,
                            return_tensors="np")["input_ids"]
        else:
            texts = [r["text"] for row in rows for r in row["reviews"]]
            encoded = tokenizer(texts, padding="max_length", truncation=True, max_length=27,
                                return_tensors="np")["input_ids"].reshape(len(rows), 5, 27)
            ids = np.column_stack([encoded[:, 0, 0], encoded[:, :, 1:].reshape(len(rows), -1)])
        batches.append(ids.astype(np.int32))
    return np.concatenate(batches)


def content_weights(tokenizer, ids):
    vocab = tokenizer.get_vocab()
    df = np.zeros(len(vocab), dtype=np.float64)
    for batch in np.array_split(ids, 120):
        sorted_ids = np.sort(batch, axis=1)
        keep = sorted_ids[:, 1:] != sorted_ids[:, :-1]
        df += np.bincount(sorted_ids[:, 1:][keep], minlength=len(df))
        df += np.bincount(sorted_ids[:, 0], minlength=len(df))
    weights = np.log((len(ids) + 1) / (df + 1)).clip(.5, 8)
    for term, j in vocab.items():
        if term in ENGLISH_STOP_WORDS or term.startswith("[") or not any(c.isalnum() for c in term):
            weights[j] = 0.
        elif term.startswith("##"):
            weights[j] *= .70
    return torch.as_tensor(weights, dtype=torch.float32, device="cuda")


def hidden(model, ids):
    mask = ids.ne(0).long()
    # Padded review slots have no attention and do not consume position numbers.
    positions = (mask.cumsum(1) - 1).clamp(min=0)
    with torch.autocast("cuda", dtype=torch.float16):
        return model(input_ids=ids, attention_mask=mask, position_ids=positions).last_hidden_state


def make_projection(model, ids, weights):
    sample = []
    for batch in ids[:1024].split(64):
        h = hidden(model, batch)
        sample.append(h[weights[batch] > 0].float())
    x = torch.cat(sample)
    avg = x.mean(0)
    x = x - avg
    e, v = torch.linalg.eigh(x.T @ x / len(x))
    projection = v[:, -DIM:] * e[-DIM:].clamp(min=1.e-6).pow(-.25)
    return avg, projection


@torch.inference_mode()
def cache_tokens(args):
    tokenizer, model = load_encoder(args.model_dir)
    model.eval()
    for name in ("catalog", "train_gold", "test_queries"):
        file = args.data_dir / (name + ".json")
        if (args.cache / (name + ".sha256")).read_text() != hashlib.sha256(file.read_bytes()).hexdigest():
            raise ValueError("Embedding data and token data differ")
        docs = name == "catalog"
        rows = load_records(args.data_dir, file.name)
        if docs:
            rows.sort(key=lambda row: row["item_id"])
        else:
            dest = args.cache / (name + ".tokens.npy")
            if dest.is_file():
                continue
        raw = tokenize(tokenizer, rows, docs)
        del rows
        ids = torch.as_tensor(raw, device="cuda", dtype=torch.long)
        if docs:
            weights = content_weights(tokenizer, raw)
            avg, proj = make_projection(model, ids, weights)
        dest = args.cache / (name + ".tokens.npy")
        if dest.is_file():
            continue
        length = DOCS if docs else 5 * QPER
        shape = (len(ids), length, DIM + 1)
        part = dest.with_suffix(".part")
        cursor = dest.with_suffix(".cursor")
        resume = part.exists() and cursor.exists()
        begin = int(cursor.read_text()) if resume else 0
        arr = np.lib.format.open_memmap(part, "r+" if resume else "w+", dtype="float16", shape=shape)
        print("Encoding contextual tokens", name, begin, flush=True)
        for i in range(begin, len(ids), 64):
            b = ids[i:i + 64]
            h = hidden(model, b)
            wt = weights[b]
            if docs:
                bonus = torch.arange(b.shape[1], device="cuda") < 32
                cols = (wt * (1. + bonus * .55)).topk(length).indices
            else:
                cols = wt[:, 1:].reshape(len(b), 5, 26).topk(QPER).indices
                cols = (cols + 26 * torch.arange(5, device="cuda")[None, :, None] + 1).flatten(1)
            valid = wt.gather(1, cols)
            chosen = h.gather(1, cols.unsqueeze(2).expand(-1, -1, h.shape[-1])).float()
            vectors = F.normalize((chosen - avg) @ proj, dim=2)
            vectors[valid == 0] = 0
            arr[i:i+len(b)] = torch.cat([vectors, valid.unsqueeze(2)], dim=2).half().cpu().numpy()
            end = i + len(b)
            if end % 6400 == 0 or end == len(ids):
                arr.flush()
                cursor.write_text(str(end))
                print(name, end, "/", len(ids), flush=True)
        del arr
        part.replace(dest)
        cursor.unlink(missing_ok=True)


def weighted(x, weight):
    return (x * weight).sum(-1) / weight.sum(-1).clamp(min=1)


@torch.inference_mode()
def maxsim(cache, name, documents):
    result = cache / (name + ".late.npy")
    if result.exists():
        return
    queries = np.load(cache / (name + ".tokens.npy"), mmap_mode="r")
    ids = np.load(cache / (name + ".multi_ids.npy"))
    out = []
    for start in range(0, len(ids), 48):
        sl = slice(start, start + 48)
        q = torch.as_tensor(np.array(queries[sl]), device="cuda")
        d = documents[torch.as_tensor(ids[sl], dtype=torch.long, device="cuda")]
        sims = (q[:, None, :, :DIM] @ d[:, :, :, :DIM].transpose(-1, -2)).clamp_min_(0)
        qw = q[:, None, :, -1].float()
        dw = d[:, :, :, -1].float()
        qbest = sims.amax(3).float()
        dbest = sims.amax(2).float()
        residual = qbest - qbest.mean(1, keepdim=True)
        per = weighted(qbest.unflatten(-1, (5, QPER)), qw.unflatten(-1, (5, QPER)))
        rel = per - per.amax(1, keepdim=True)
        feat = [weighted(qbest, qw), weighted(qbest, (qw > 0).float()), weighted(dbest, dw),
                weighted(dbest, (dw > 0).float()), weighted(qbest ** 2, qw),
                weighted(qbest, qw ** 2), weighted(dbest, dw ** 2), qbest.amax(2),
                weighted(residual.clamp(min=0), qw), residual.amax(2), residual.amin(2),
                per.amax(2), per.amin(2), per.std(2), rel.amax(2), rel.amin(2), rel.std(2)]
        for cutoff in (.45, .65, .8):
            feat += [weighted((qbest > cutoff).float(), qw), weighted((dbest > cutoff).float(), dw)]
        out.append(torch.stack(feat, 2).cpu().numpy())
        if start % 4800 == 0:
            print("Late interaction", name, start, "/", len(ids), flush=True)
    save_array(result, np.concatenate(out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    setup()
    cache_tokens(args)
    torch.cuda.empty_cache()
    documents = torch.from_numpy(np.load(args.cache / "catalog.tokens.npy")).cuda()
    for name in ("train_gold", "test_queries"):
        maxsim(args.cache, name, documents)


if __name__ == "__main__":
    main()
