"""SmartComplete: top-3 next-word suggestions via Linear Interpolation and Stupid Backoff.

Usage:
  python app.py                               interactive prompt  (customer-support corpus)
  python app.py "please share your"           one-shot
  python app.py --corpus brown "one of the"   use the Brown corpus (needs NLTK Brown data, see lm.py)

Hyper-parameters (lambda, alpha) are the ones selected on the Brown validation set in experiments.py / acc_tune.py.
The word the user just typed is never suggested again (avoids 'the the')."""
import sys, json, os
from lm import *

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results.json")))
LAM = tuple(json.load(open(os.path.join(HERE, "acc_tune.json")))["best"])    # accuracy-tuned lambda (report, Task 5/6)
ALPHA = float(R["best_alpha"])

def build(corpus="support"):
    if corpus == "brown":
        train, _, _ = split_data(load_sentences()); voc = Vocab(train, 2)       # same pipeline as experiments.py
    else:
        train = load_support(); voc = Vocab(train, 1)                           # tiny corpus: keep every word, train on all of it
    return voc, NGram([voc.enc(s) for s in train], voc.V)

def suggest(text, voc, m, k=3):
    toks = tokenize(text)
    ids = [0, 0] + voc.enc(toks)
    u, v = ids[-2], ids[-1]
    out = {}
    for name, mod, kw in (("Interpolation", "interp_tri", dict(lam=LAM)), ("Stupid Backoff", "sb", dict(alpha=ALPHA))):
        cand = m.predict(mod, u, v, k + 1, **kw)
        out[name] = [voc.itos[i] for i in cand if not (i == v and v > 2)][:k]   # drop an immediate repeat of the last word
    return out

if __name__ == "__main__":
    args = sys.argv[1:]; corpus = "support"
    if args[:1] == ["--corpus"]: corpus, args = args[1], args[2:]
    voc, m = build(corpus)
    def show(t):
        print(f"\nInput: {t!r}")
        for k, v in suggest(t, voc, m).items(): print(f"  {k:15s}: {', '.join(v)}")
    if args: show(" ".join(args))
    else:
        print(f"SmartComplete [{corpus} corpus] (lambda={LAM}, alpha={ALPHA}). Empty line to quit.")
        while True:
            t = input("\n> ").strip()
            if not t: break
            show(t)
