"""N-gram language models from scratch (no LM libraries). Used by experiments.py and app.py."""
import os, re, random, math, glob
from collections import Counter, defaultdict
import numpy as np

BOS, EOS, UNK = "<s>", "</s>", "<unk>"
# Brown corpus location (portable): set env var BROWN_DIR, otherwise ~/nltk_data/corpora/brown.
# Get it with:  python -c "import nltk; nltk.download('brown')"   (NLTK is used ONLY to download the raw text)
BROWN_DIR = os.environ.get("BROWN_DIR", os.path.join(os.path.expanduser("~"), "nltk_data", "corpora", "brown"))
SUPPORT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "support_corpus.txt")

# ---------------- Task 1: data preparation ----------------
def clean_word(w):
    w = w.lower().strip("`'\".,;:!?()-_*")             # lower-case, strip surrounding punctuation
    return w if re.search(r"[a-z]", w) else ""        # drop pure punctuation / numbers

def clean_token(tok):
    return clean_word(tok.rsplit("/", 1)[0])           # Brown token "word/TAG": drop the POS tag

def tokenize(text):
    """Plain-text tokenizer used by the app and the support corpus."""
    return [t for t in (clean_word(w) for w in text.split()) if t]

def load_support(path=SUPPORT_FILE):
    """Small customer-support corpus: one sentence per line."""
    return [t for t in (tokenize(l) for l in open(path, encoding="utf-8")) if len(t) >= 3]

def load_sentences(path=BROWN_DIR):
    sents = []
    files = sorted(glob.glob(os.path.join(path, "c[a-r][0-9][0-9]")))
    if not files:
        raise FileNotFoundError(f"Brown corpus not found in {path!r}. Run  python -c \"import nltk; nltk.download('brown')\"  "
                                f"or set the BROWN_DIR environment variable to the folder containing ca01, ca02, ...")
    for f in files:
        for line in open(f, encoding="latin-1"):
            toks = [clean_token(t) for t in line.split()]
            toks = [t for t in toks if t]
            if len(toks) >= 3: sents.append(toks)
    return sents

def split_data(sents, seed=42):
    s = sents[:]; random.Random(seed).shuffle(s)
    n = len(s); a, b = int(.8*n), int(.9*n)
    return s[:a], s[a:b], s[b:]

class Vocab:
    def __init__(self, train, min_count=2):
        c = Counter(w for s in train for w in s)
        words = sorted([w for w, k in c.items() if k >= min_count], key=lambda w: (-c[w], w))
        self.itos = [BOS, EOS, UNK] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.V = len(self.itos)
    def enc(self, s): return [self.stoi.get(w, 2) for w in s]

# ---------------- Task 2: count-based models ----------------
class NGram:
    """Holds unigram/bigram/trigram counts + MLE / interpolation / stupid-backoff scorers."""
    def __init__(self, train_ids, V):
        self.V = V
        self.c1 = np.zeros(V); self.c2 = Counter(); self.c3 = Counter()
        self.h2 = Counter(); self.h3 = Counter()       # history counts
        for s in train_ids:
            t = [0] + s + [1]
            for w in t[1:]: self.c1[w] += 1
            for a, b in zip(t, t[1:]): self.c2[(a, b)] += 1; self.h2[a] += 1
            t = [0, 0] + s + [1]
            for a, b, c in zip(t, t[1:], t[2:]): self.c3[(a, b, c)] += 1; self.h3[(a, b)] += 1
        self.N = self.c1.sum()
        self.p1 = self.c1 / self.N
        s2, s3 = defaultdict(lambda: ([], [])), defaultdict(lambda: ([], []))
        for (a, b), k in self.c2.items(): s2[a][0].append(b); s2[a][1].append(k)
        for (a, b, c), k in self.c3.items(): s3[(a, b)][0].append(c); s3[(a, b)][1].append(k)
        self.s2 = {k: (np.array(i), np.array(v, float)) for k, (i, v) in s2.items()}
        self.s3 = {k: (np.array(i), np.array(v, float)) for k, (i, v) in s3.items()}
        self.rank_mask = np.zeros(V, bool); self.rank_mask[[0, 1, 2]] = True   # never suggest <s>,</s>,<unk>
        self.uni_order = [i for i in np.argsort(-self.c1, kind="stable") if i > 2]

    # ---- scalar MLE probabilities (0 when history unseen) ----
    def P1(self, w): return self.p1[w]
    def P2(self, w, v): return self.c2.get((v, w), 0) / self.h2[v] if self.h2[v] else 0.0
    def P3(self, w, u, v):
        h = self.h3.get((u, v), 0); return self.c3.get((u, v, w), 0) / h if h else 0.0

    # ---- interpolation (weights re-normalised over the orders whose history was seen) ----
    def interp_prob(self, w, u, v, lam):
        """lam=(l1,l2,l3) trigram; lam=(l1,l2) bigram (u ignored)."""
        if len(lam) == 2:
            l1, l2 = lam; m2 = self.h2[v] > 0
            return (l1 * self.P1(w) + l2 * m2 * self.P2(w, v)) / (l1 + l2 * m2)
        l1, l2, l3 = lam; m2 = self.h2[v] > 0; m3 = self.h3.get((u, v), 0) > 0
        return (l1*self.P1(w) + l2*m2*self.P2(w, v) + l3*m3*self.P3(w, u, v)) / (l1 + l2*m2 + l3*m3)

    def interp_vec(self, u, v, lam):
        """Full distribution over the vocabulary (index 0 = <s> is never predicted -> 0)."""
        if len(lam) == 2: l1, l2, l3 = lam[0], lam[1], 0.0
        else: l1, l2, l3 = lam
        t3 = self.s3.get((u, v)) if l3 else None
        t2 = self.s2.get(v)
        z = l1 + (l2 if t2 is not None else 0) + (l3 if t3 is not None else 0)
        vec = l1 * self.p1
        if t2 is not None: vec = vec.copy(); vec[t2[0]] += l2 * t2[1] / t2[1].sum()
        if t3 is not None: vec = vec.copy(); vec[t3[0]] += l3 * t3[1] / t3[1].sum()
        vec = vec / z; vec = vec.copy(); vec[0] = 0.0
        return vec

    # ---- stupid backoff ----
    def sb_vec(self, u, v, alpha):
        vec = alpha * alpha * self.p1
        t2 = self.s2.get(v)
        if t2 is not None: vec = vec.copy(); vec[t2[0]] = alpha * t2[1] / self.h2[v]
        t3 = self.s3.get((u, v))
        if t3 is not None: vec = vec.copy(); vec[t3[0]] = t3[1] / self.h3[(u, v)]
        vec = vec.copy(); vec[0] = 0.0
        return vec

    def sb_score(self, w, u, v, alpha):
        if self.c3.get((u, v, w), 0) > 0: return self.c3[(u, v, w)] / self.h3[(u, v)]
        if self.c2.get((v, w), 0) > 0: return alpha * self.c2[(v, w)] / self.h2[v]
        return alpha * alpha * self.p1[w]

    # ---- top-k next-word suggestions ----
    def _topk(self, vec, k=3):
        x = np.where(self.rank_mask, -1.0, vec) - np.arange(self.V) * 1e-18
        idx = np.argpartition(-x, k)[:k]; idx = idx[np.argsort(-x[idx])]
        return [int(i) for i in idx if x[i] > 0]
    def _topk_counts(self, ids, cnts, k=3):
        o = sorted(zip(ids, cnts), key=lambda t: (-t[1], t[0]))
        return [int(i) for i, _ in o if i > 2][:k]

    def predict(self, model, u, v, k=3, **kw):
        if model == "unigram": return [int(i) for i in self.uni_order[:k]]
        if model == "bigram":
            t = self.s2.get(v); return self._topk_counts(*t, k) if t else []      # pure MLE: no fallback
        if model == "trigram":
            t = self.s3.get((u, v)); return self._topk_counts(*t, k) if t else []
        if model == "interp_bi": return self._topk(self.interp_vec(u, v, kw["lam"]), k)
        if model == "interp_tri": return self._topk(self.interp_vec(u, v, kw["lam"]), k)
        if model == "sb": return self._topk(self.sb_vec(u, v, kw["alpha"]), k)

# ---------------- evaluation ----------------
def target_stream(sents_ids):
    """(u, v, w) for every predicted token incl </s>."""
    for s in sents_ids:
        t = [0, 0] + s + [1]
        for a, b, c in zip(t, t[1:], t[2:]): yield a, b, c

def perplexity(probs):
    probs = np.asarray(probs, float)
    if (probs <= 0).any(): return float("inf")
    return float(np.exp(-np.mean(np.log(probs))))

def accuracy(m, sents_ids, model, **kw):
    """Top-1/Top-3 over positions whose target is a real in-vocabulary word (not </s>, not <unk>)."""
    n = h1 = h3 = 0; cache = {}
    for u, v, w in target_stream(sents_ids):
        if w <= 2: continue
        key = (u, v) if model in ("trigram", "interp_tri", "sb") else (v,) if model != "unigram" else ()
        if key not in cache: cache[key] = m.predict(model, u, v, 3, **kw)
        p = cache[key]; n += 1; h1 += (len(p) > 0 and p[0] == w); h3 += (w in p)
    return h1 / n, h3 / n, n
