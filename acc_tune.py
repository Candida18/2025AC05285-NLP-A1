"""Supplementary: tune interpolation weights for next-word *accuracy* (validation), compare with the PP-tuned weights."""
import json, itertools
from lm import *
train, val, test = split_data(load_sentences()); voc = Vocab(train, 2)
tr, va, te = ([voc.enc(s) for s in d] for d in (train, val, test)); m = NGram(tr, voc.V)
R = json.load(open("results.json")); out = {}
grid = [(l1, l2, round(1-l1-l2, 3)) for l1 in (0.01, 0.05, 0.1, 0.2) for l2 in (0.1, 0.2, 0.3, 0.4) if l1+l2 < 0.95]
res = []
for lam in grid:
    a1, a3, _ = accuracy(m, va, "interp_tri", lam=lam); res.append((lam, a1, a3)); print(lam, round(a1, 4), round(a3, 4), flush=True)
best = max(res, key=lambda r: (r[1], r[2]))
t1, t3, _ = accuracy(m, te, "interp_tri", lam=best[0])
# test perplexity of the accuracy-tuned weights
import numpy as np
st = list(target_stream(te)); l1, l2, l3 = best[0]
pp = perplexity([m.interp_prob(w, u, v, best[0]) for u, v, w in st])
out = dict(grid=res, best=best[0], val_top1=best[1], val_top3=best[2], test_top1=t1, test_top3=t3, test_pp=pp)
json.dump(out, open("acc_tune.json", "w"), indent=1); print(out)
