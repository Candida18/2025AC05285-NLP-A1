"""Part A - hand-checkable numerical solutions, computed from scratch.
Conventions: <s> start token, </s> end token (a predicted token), <s> is never predicted.
Unigram P(w)=c(w)/N, N = number of tokens incl. </s>, excl. <s>.
Trigram contexts of the first word use <s> <s>; bigram contexts use a single <s>."""
from collections import Counter
from fractions import Fraction as F
import math

corpus = ["please share your order id", "please share your phone number",
          "your order id is shipped", "share your order id again"]
sents = [s.split() for s in corpus]

uni, bi, tri = Counter(), Counter(), Counter()
bictx, trictx = Counter(), Counter()
for s in sents:
    t = ["<s>"] + s + ["</s>"]
    for w in t[1:]: uni[w] += 1
    for a, b in zip(t, t[1:]): bi[(a, b)] += 1; bictx[a] += 1
    t2 = ["<s>", "<s>"] + s + ["</s>"]
    for a, b, c in zip(t2, t2[1:], t2[2:]): tri[(a, b, c)] += 1; trictx[(a, b)] += 1
N = sum(uni.values())

def P1(w): return F(uni[w], N)
def P2(w, v): return F(bi[(v, w)], bictx[v]) if bictx[v] else F(0)
def P3(w, u, v): return F(tri[(u, v, w)], trictx[(u, v)]) if trictx[(u, v)] else F(0)

def show(title, d):
    print(f"\n--- {title} ---")
    for k, v in sorted(d.items(), key=lambda kv: (-kv[1], kv[0])): print(f"  {k}: {v}")

if __name__ == "__main__":
    print("N (tokens incl </s>) =", N)
    show("Unigram counts", uni)
    show("Bigram counts", bi)
    show("Trigram counts", tri)
    print("\nQ1b MLE")
    print(" P(order|your)        =", P2("order", "your"), float(P2("order", "your")))
    print(" P(id|order)          =", P2("id", "order"))
    print(" P(order|share,your)  =", P3("order", "share", "your"))
    print(" P(id|your)           =", P2("id", "your"))

    print("\nQ2 interpolation (l3,l2,l1)=(.5,.3,.2)")
    def interp(w, u, v, l3=.5, l2=.3, l1=.2):
        return l3*float(P3(w,u,v)) + l2*float(P2(w,v)) + l1*float(P1(w))
    for w in ["order", "id"]:
        print(f" P({w}|share,your) = {interp(w,'share','your'):.6f}",
              f"[{float(P3(w,'share','your')):.4f}, {float(P2(w,'your')):.4f}, {float(P1(w)):.4f}]")

    print("\nQ3 stupid backoff alpha=0.4")
    def S(w, u, v, a=.4):
        if tri[(u,v,w)] > 0: return tri[(u,v,w)]/trictx[(u,v)]
        if bi[(v,w)] > 0:    return a*bi[(v,w)]/bictx[v]
        return a*a*float(P1(w))
    for w in ["order", "phone", "id"]: print(f" S({w}|share,your) = {S(w,'share','your'):.6f}")
    tot = sum(S(w,'share','your') for w in uni)
    print(f" sum over vocabulary = {tot:.6f}  (not 1)")

    print("\nQ4 perplexity, test: <s> please share your id </s>")
    test = ["<s>", "please", "share", "your", "id", "</s>"]
    pairs = list(zip(test, test[1:])); n = len(pairs)
    pu = [float(P2(w, v)) for v, w in pairs]
    print(" unsmoothed bigram factors:", [round(x, 4) for x in pu], "P =", math.prod(pu))
    pi = [0.7*float(P2(w, v)) + 0.3*float(P1(w)) for v, w in pairs]
    print(" interpolated (0.7) factors:", [round(x, 5) for x in pi])
    P = math.prod(pi); print(f" P = {P:.8f}  PP = {P**(-1/n):.4f}  (N={n})")
    print(" log2 P =", math.log2(P), " cross-entropy =", -math.log2(P)/n)
