import json, itertools, time, random
import numpy as np
from lm import *

t0 = time.time()
sents = load_sentences()
train, val, test = split_data(sents)
voc = Vocab(train, min_count=2)
tr, va, te = ([voc.enc(s) for s in d] for d in (train, val, test))
m = NGram(tr, voc.V)
R = {}
ntok = lambda d: sum(len(s) + 1 for s in d)
R["data"] = dict(sentences=len(sents), train=len(train), val=len(val), test=len(test),
                 tokens_train=ntok(train), tokens_val=ntok(val), tokens_test=ntok(test),
                 vocab=voc.V, raw_types=len(set(w for s in train for w in s)),
                 unk_rate_test=float(np.mean([w == 2 for s in te for w in s])),
                 uni=int((m.c1 > 0).sum()), bi=len(m.c2), tri=len(m.c3))
print(R["data"], f"{time.time()-t0:.0f}s")

def comps(data):
    """component MLE probabilities for every predicted token (incl </s>)."""
    st = list(target_stream(data))
    p1 = np.array([m.P1(w) for u, v, w in st]); p2 = np.array([m.P2(w, v) for u, v, w in st])
    p3 = np.array([m.P3(w, u, v) for u, v, w in st])
    m2 = np.array([m.h2[v] > 0 for u, v, w in st], float); m3 = np.array([m.h3.get((u, v), 0) > 0 for u, v, w in st], float)
    return p1, p2, p3, m2, m3
def pp_bi(C, l1, l2):
    p1, p2, p3, m2, m3 = C; return perplexity((l1*p1 + l2*m2*p2) / (l1 + l2*m2))
def pp_tri(C, l1, l2, l3):
    p1, p2, p3, m2, m3 = C; return perplexity((l1*p1 + l2*m2*p2 + l3*m3*p3) / (l1 + l2*m2 + l3*m3))
Cv, Ct = comps(va), comps(te)

# ---- Task 3: interpolation weight search on validation ----
named_bi = [(0.5, 0.5), (0.3, 0.7), (0.1, 0.9), (0.2, 0.8)]
R["bi_named"] = {str(l): pp_bi(Cv, *l) for l in named_bi}
grid_bi = [(round(1-x, 2), round(x, 2)) for x in np.arange(0.05, 1.0, 0.05)]
R["bi_grid"] = [(l[1], pp_bi(Cv, *l)) for l in grid_bi]
best_bi = min(grid_bi, key=lambda l: pp_bi(Cv, *l))
named_tri = [(0.2, 0.3, 0.5), (0.1, 0.3, 0.6), (0.3, 0.4, 0.3), (0.1, 0.2, 0.7), (0.5, 0.3, 0.2)]
R["tri_named"] = {str(l): pp_tri(Cv, *l) for l in named_tri}
grid_tri = [(round(a/20, 2), round(b/20, 2), round(1 - a/20 - b/20, 2)) for a in range(1, 19) for b in range(1, 19) if a + b <= 19]
R["tri_grid"] = [(l, pp_tri(Cv, *l)) for l in grid_tri]
best_tri = min(grid_tri, key=lambda l: pp_tri(Cv, *l))
R["best_bi"] = best_bi; R["best_tri"] = best_tri
R["best_bi_val_pp"] = pp_bi(Cv, *best_bi); R["best_tri_val_pp"] = pp_tri(Cv, *best_tri)
print("best bi", best_bi, R["best_bi_val_pp"], "best tri", best_tri, R["best_tri_val_pp"])

# sum-to-one verification (seen contexts, rare contexts, unseen contexts)
rng = random.Random(0); st = list(target_stream(te)); ctxs = [(u, v) for u, v, _ in rng.sample(st, 200)]
ctxs += [(0, 0), (2, 2), (5, 2), (10, 30000 % voc.V)]
sums_i = [m.interp_vec(u, v, best_tri).sum() for u, v in ctxs]
sums_b = [m.interp_vec(u, v, best_bi).sum() for u, v in ctxs]
R["sum_interp_tri"] = (min(sums_i), max(sums_i)); R["sum_interp_bi"] = (min(sums_b), max(sums_b))
# consistency of dense vs scalar
u, v, w = st[100]; assert abs(m.interp_vec(u, v, best_tri)[w] - m.interp_prob(w, u, v, best_tri)) < 1e-12
sums_sb = [m.sb_vec(u, v, 0.4).sum() for u, v in ctxs[:200]]
R["sum_sb"] = (min(sums_sb), max(sums_sb), float(np.mean(sums_sb)))
print("sums", R["sum_interp_tri"], R["sum_interp_bi"], R["sum_sb"])

# ---- Task 4: stupid backoff alpha on validation accuracy ----
R["sb_alpha"] = {}
for a in (0.2, 0.4, 0.6):
    a1, a3, n = accuracy(m, va, "sb", alpha=a); R["sb_alpha"][a] = (a1, a3)
    print("alpha", a, a1, a3, f"{time.time()-t0:.0f}s")
best_alpha = max(R["sb_alpha"], key=lambda a: R["sb_alpha"][a]); R["best_alpha"] = best_alpha
R["val_n_pred"] = n
# compare actual predictions across alpha: example contexts + how often the top-1 / top-3 set changes on validation
def ctx_ids(text): ids = [0, 0] + voc.enc(text.split()); return ids[-2], ids[-1]
R["sb_examples"] = {}
for text in ["please share your", "one of", "it was a", "he said that", "in the", "there is no"]:
    u, v = ctx_ids(text)
    R["sb_examples"][text] = {str(a): [voc.itos[i] for i in m.predict("sb", u, v, 3, alpha=a)] for a in (0.2, 0.4, 0.6)}
cache = {}; n_pos = d_top1 = d_set = 0
for u, v, w in target_stream(va):
    if w <= 2: continue
    if (u, v) not in cache: cache[(u, v)] = [m.predict("sb", u, v, 3, alpha=a) for a in (0.2, 0.4, 0.6)]
    p = cache[(u, v)]; n_pos += 1
    d_top1 += len({q[0] if q else -1 for q in p}) > 1; d_set += len({tuple(sorted(q)) for q in p}) > 1
R["sb_diff"] = dict(top1_changes=d_top1 / n_pos, top3_set_changes=d_set / n_pos)
print(R["sb_examples"], R["sb_diff"])

# ---- Task 5: test evaluation ----
p1t, p2t, p3t, m2t, m3t = Ct
res = {}
res["Unigram"] = dict(pp=perplexity(p1t), zero=float(np.mean(p1t <= 0)))
res["Bigram"] = dict(pp=perplexity(p2t), zero=float(np.mean(p2t <= 0)), pp_nz=perplexity(p2t[p2t > 0]))
res["Trigram"] = dict(pp=perplexity(p3t), zero=float(np.mean(p3t <= 0)), pp_nz=perplexity(p3t[p3t > 0]))
res["Interpolated Bigram"] = dict(pp=pp_bi(Ct, *best_bi))
res["Interpolated Trigram"] = dict(pp=pp_tri(Ct, *best_tri))
res["Stupid Backoff"] = dict(pp=None)
runs = {"Unigram": ("unigram", {}), "Bigram": ("bigram", {}), "Trigram": ("trigram", {}),
        "Interpolated Bigram": ("interp_bi", dict(lam=best_bi)),
        "Interpolated Trigram": ("interp_tri", dict(lam=best_tri)),
        "Stupid Backoff": ("sb", dict(alpha=best_alpha))}
for name, (mod, kw) in runs.items():
    a1, a3, n = accuracy(m, te, mod, **kw); res[name].update(top1=a1, top3=a3)
    print(name, res[name], f"{time.time()-t0:.0f}s")
R["test"] = res; R["test_n_pred"] = n
# also: accuracy of interpolated trigram with the paper-style fixed weights for reference
json.dump(R, open("results.json", "w"), indent=1, default=str)

# ---- figures ----
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
names = list(res)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
pp_names = ["Unigram", "Interpolated Bigram", "Interpolated Trigram"]
vals = [res[n]["pp"] for n in pp_names]
b = ax[0].bar(pp_names, vals, color=["#9aa5b1", "#4c78a8", "#2f5d8a"])
for r, v in zip(b, vals): ax[0].text(r.get_x()+r.get_width()/2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
ax[0].set_ylabel("Test perplexity (lower = better)"); ax[0].set_title("Perplexity (smoothed/applicable models)\nBigram & Trigram MLE = ∞ (zero probabilities)", fontsize=10)
ax[0].tick_params(axis="x", labelsize=8)
x = np.arange(len(names)); w = .38
ax[1].bar(x-w/2, [100*res[n]["top1"] for n in names], w, label="Top-1", color="#4c78a8")
ax[1].bar(x+w/2, [100*res[n]["top3"] for n in names], w, label="Top-3", color="#f58518")
for i, n in enumerate(names):
    ax[1].text(i-w/2, 100*res[n]["top1"], f"{100*res[n]['top1']:.1f}", ha="center", va="bottom", fontsize=7)
    ax[1].text(i+w/2, 100*res[n]["top3"], f"{100*res[n]['top3']:.1f}", ha="center", va="bottom", fontsize=7)
ax[1].set_xticks(x); ax[1].set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8)
ax[1].set_ylabel("Accuracy (%)"); ax[1].set_title("Next-word prediction accuracy (test)", fontsize=10); ax[1].legend()
plt.tight_layout(); plt.savefig("fig_eval.png", dpi=160); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].plot([g[0] for g in R["bi_grid"]], [g[1] for g in R["bi_grid"]], marker="o", ms=3)
ax[0].set_xlabel("λ2 (bigram weight), λ1 = 1-λ2"); ax[0].set_ylabel("Validation perplexity"); ax[0].set_title("Interpolated bigram", fontsize=10)
l3 = sorted(set(g[0][2] for g in R["tri_grid"]))
bestpp = [min(p for l, p in R["tri_grid"] if l[2] == x) for x in l3]
ax[1].plot(l3, bestpp, marker="o", ms=3, color="#2f5d8a"); ax[1].set_xlabel("λ3 (trigram weight)")
ax[1].set_ylabel("Best validation PP over (λ1,λ2)"); ax[1].set_title("Interpolated trigram", fontsize=10)
al = list(R["sb_alpha"]); xx = np.arange(len(al)); ww = .38
t1 = [100*R["sb_alpha"][a][0] for a in al]; t3 = [100*R["sb_alpha"][a][1] for a in al]
ax[2].bar(xx-ww/2, t1, ww, label="Top-1", color="#4c78a8"); ax[2].bar(xx+ww/2, t3, ww, label="Top-3", color="#f58518")
for i in range(len(al)):
    ax[2].text(xx[i]-ww/2, t1[i], f"{t1[i]:.2f}", ha="center", va="bottom", fontsize=7)
    ax[2].text(xx[i]+ww/2, t3[i], f"{t3[i]:.2f}", ha="center", va="bottom", fontsize=7)
ax[2].set_xticks(xx); ax[2].set_xticklabels([str(a) for a in al]); ax[2].set_ylim(0, 34); ax[2].legend(loc="upper center", ncol=2, fontsize=8)
ax[2].set_xlabel("α"); ax[2].set_ylabel("Validation accuracy (%)"); ax[2].set_title("Stupid Backoff (axis starts at 0:\nα barely matters)", fontsize=10)
plt.tight_layout(); plt.savefig("fig_tuning.png", dpi=160); plt.close()
print("done", f"{time.time()-t0:.0f}s")
