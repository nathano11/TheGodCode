#!/usr/bin/env python3
"""Tower shortcut for the dyadic strict groups A_{2,r}(E_a).

Family: primes q = 3 mod 8 and d = 7 mod 16, E_a = Q(zeta_{2^(a+2)})^+ (sqrt(-q), sqrt(-d)).

SLOW ROUTE (formula (1) of Dyadic_Window_Orders.md): layer a needs the L-values of all
2^a characters of Gal(Q_a/Q), summed at modulus 2^(a+2) q d. The work doubles per layer.

SHORTCUT (section 8 rule (9), plus the three-value rule of sections 1 and 8): two
character sums at modulus 16 q d (three when alpha = 1) give the invariant factors at
EVERY layer. When both weight-one valuations lie in {2, 3} they also fix every odd weight.

Both routes rest on the same published identification (Mizusawa, (P) = (Phi)). Agreement
checks the algebra and the arithmetic, not that identification.

Run:  python3 tower_shortcut.py            (full scan + validation, a few minutes)
      python3 tower_shortcut.py --quick    (smaller bounds)
"""
from fractions import Fraction as F
from math import comb
import json
import random
import sys
import time

import numpy as np


# ---------------------------------------------------------------- basics
def primes_upto(n):
    s = bytearray([1]) * (n + 1)
    s[0:2] = b"\x00\x00"
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(s[i * i::i]))
    return [i for i in range(n + 1) if s[i]]


def legendre_table(p):
    t = -np.ones(p, dtype=np.int64)
    t[0] = 0
    t[(np.arange(1, p, dtype=np.int64) ** 2) % p] = 1
    return t


def bernoulli_numbers(n):  # convention B_1 = -1/2
    B = [F(0)] * (n + 1)
    B[0] = F(1)
    for k in range(1, n + 1):
        B[k] = -sum(comb(k + 1, j) * B[j] for j in range(k)) / (k + 1)
    return B


BERN = bernoulli_numbers(24)


def v2(x):
    x = F(x)
    if x == 0:
        raise ZeroDivisionError("v2(0)")
    n, m = abs(x.numerator), x.denominator
    return ((n & -n).bit_length() - 1) - ((m & -m).bit_length() - 1)


def dlog_table(K):
    """e(c) for odd c mod 2^K, where c = +-5^e. Entries for even c are -1."""
    mod = 1 << K
    tab = -np.ones(mod, dtype=np.int64)
    p = 1
    for e in range(1 << (K - 2)):
        tab[p] = e
        tab[(-p) % mod] = e
        p = p * 5 % mod
    return tab


# ------------------------------------------------- character power sums
def class_power_sums(q, d, K, classes, nmax, chunk=1 << 13):
    """M[c][k] = sum of psi(b) * b^k over odd b in [1, 2^K q d) with e(b) = c mod classes.

    psi is the quadratic character of Q(sqrt(qd)) (qd = 1 mod 4), psi(b) = (b/q)(b/d).
    Exact: int64 where it provably cannot overflow, Python integers otherwise."""
    m = (1 << K) * q * d
    Lq, Ld, dl = legendre_table(q), legendre_table(d), dlog_table(K)
    M = [[0] * (nmax + 1) for _ in range(classes)]
    use_int64 = nmax <= 2 and m * m * chunk < 9 * 10 ** 18
    mask = (1 << K) - 1
    for start in range(1, m, 2 * chunk):
        b = np.arange(start, min(start + 2 * chunk, m), 2, dtype=np.int64)
        psi = Lq[b % q] * Ld[b % d]
        keep = psi != 0
        b, psi = b[keep], psi[keep]
        e = dl[b & mask] % classes
        for c in range(classes):
            sel = e == c
            if not sel.any():
                continue
            bc, w = b[sel], psi[sel]
            if use_int64:
                cur = w.copy()
                for k in range(nmax + 1):
                    M[c][k] += int(cur.sum())
                    if k < nmax:
                        cur = cur * bc
            else:
                bo, cur = bc.astype(object), w.astype(object)
                for k in range(nmax + 1):
                    M[c][k] += int(cur.sum())
                    if k < nmax:
                        cur = cur * bo
    return m, M


# --------------------------------------- arithmetic in Q(zeta_{2^J})
def power_basis(e, J):
    """zeta_{2^J}^e in the basis 1, x, ..., x^(h-1) of Q[x]/(x^h + 1), h = 2^(J-1)."""
    if J == 0:
        return [F(1)]
    h = 1 << (J - 1)
    e %= 1 << J
    v = [F(0)] * h
    if e < h:
        v[e] = F(1)
    else:
        v[e - h] = F(-1)
    return v


def cmul(a, b, h):
    out = [F(0)] * h
    for i, x in enumerate(a):
        if x == 0:
            continue
        for j, y in enumerate(b):
            if y == 0:
                continue
            k = i + j
            if k < h:
                out[k] += x * y
            else:
                out[k - h] -= x * y
    return out


def norm(alpha, J):
    """Product over the 2^(J-1) characters of exact order 2^J (the Galois orbit)."""
    if J <= 1:
        return alpha[0]
    h = 1 << (J - 1)
    prod = [F(1)] + [F(0)] * (h - 1)
    for t in range(1, 1 << J, 2):
        conj = [F(0)] * h
        for i, c in enumerate(alpha):
            if c == 0:
                continue
            pb = power_basis(i * t, J)
            for k in range(h):
                conj[k] += c * pb[k]
        prod = cmul(prod, conj, h)
    assert all(c == 0 for c in prod[1:]), "norm not rational"
    return prod[0]


def L_vector(M, m, n, J, classes):
    """L^(2)(1-n, psi*rho) with rho(5) = zeta_{2^J}, as a vector in Q(zeta_{2^J}).

    L(1-n, chi) = -(1/(n m)) * sum_b chi(b) m^n B_n(b/m), any modulus m (Hurwitz).
    A modulus divisible by 2 removes the Euler factor at 2, giving L^(2)."""
    coef = [comb(n, k) * BERN[n - k] * F(m) ** (n - k) for k in range(n + 1)]
    h = 1 if J == 0 else 1 << (J - 1)
    vec = [F(0)] * h
    for c in range(classes):
        Tc = sum(ck * M[c][k] for k, ck in enumerate(coef))
        if Tc == 0:
            continue
        pb = power_basis(c, J)
        for i in range(h):
            vec[i] += Tc * pb[i]
    s = -F(1, n * m)
    return [s * x for x in vec]


# ------------------------------------------------------------ the routes
def shortcut_values(q, d, r):
    """The (at most) three normalized values B_z = L^(2)(-r, psi rho_z)/2, z = 1, -1, i,
    from ONE pass at modulus 16 q d."""
    n = r + 1
    m, M = class_power_sums(q, d, 4, 4, n)
    B1 = L_vector(M, m, n, 0, 4)[0] / 2
    Bm1 = L_vector(M, m, n, 1, 4)[0] / 2
    Bi = [x / 2 for x in L_vector(M, m, n, 2, 4)]
    return B1, Bm1, Bi


def rule_factors(alpha, beta, nBi, a):
    """Exponents (e1, e2), e1 <= e2, with A_{2,r}(E_a) = C_{2^e1} + C_{2^e2}."""
    if alpha >= 2:  # 4 | C0: section 8, rule (9)
        if a == 0:
            return (0, alpha - 1)
        lo, hi = min(alpha, beta), max(alpha, beta)
        return (lo + a - 2, hi + a - 1)
    # alpha = 1, i.e. C0 = 2 mod 4: Eisenstein case, three-value rule
    if a == 0:
        ell = alpha - 1
    elif a == 1:
        ell = alpha + beta - 1
    else:
        ell = 2 * (a - 2) + alpha + beta + nBi - 1
    return (ell // 2, (ell + 1) // 2)


def slow_orders(q, d, r, A):
    """log2 |A_{2,r}(E_a)| for a = 0..A from formula (1): every character, every layer."""
    K = max(A + 2, 4)
    classes = 1 << (K - 2)
    n = r + 1
    m, M = class_power_sums(q, d, K, classes, n)
    vals = [v2(norm(L_vector(M, m, n, J, classes), J)) for J in range(A + 1)]
    return [sum(vals[:a + 1]) - (1 << a) - 1 for a in range(A + 1)]


# ----------------------------------------------- lattice (pure algebra)
def lattice_exponents(C0, C1, r, a, P=80):
    """2-adic invariant factors of X/(J^(2^a) - u^(2^a)) Y, X = <2b, c> in Y = <b, c>."""
    mod = 1 << P
    u = pow(5, -r, mod)
    Jm = [[1, -C0], [1, 1 - C1]]

    def mm(X, Y):
        return [[(X[i][0] * Y[0][j] + X[i][1] * Y[1][j]) % mod for j in range(2)] for i in range(2)]

    Jp = [row[:] for row in Jm]
    for _ in range(a):
        Jp = mm(Jp, Jp)
    up = pow(u, 1 << a, mod)
    D = [[(Jp[0][0] - up) % mod, Jp[0][1] % mod], [Jp[1][0] % mod, (Jp[1][1] - up) % mod]]
    assert D[0][0] % 2 == 0 and D[0][1] % 2 == 0, "D_a Y not inside X"
    E = [[D[0][0] // 2, D[0][1] // 2], [D[1][0], D[1][1]]]  # Y -> X coordinates

    def v2i(x):
        x %= mod
        return P if x == 0 else ((x & -x).bit_length() - 1)

    e1 = min(v2i(x) for row in E for x in row)
    det = (E[0][0] * E[1][1] - E[0][1] * E[1][0]) % mod
    return (e1, v2i(det) - e1)


def lattice_rule_check(trials=4000, seed=7):
    rng = random.Random(seed)
    checked = fails = 0
    for _ in range(trials):
        C0 = 2 * rng.randrange(-(1 << 20), 1 << 20)
        C1 = 2 * rng.randrange(-(1 << 20), 1 << 20)
        if C0 == 0:
            continue
        r = rng.choice([1, 3, 5, 7, 9, 11])
        mod = 1 << 80
        u = pow(5, -r, mod)

        def Pv(T):
            return (T * T + C1 * T + C0) % mod

        def v2i(x):
            x %= mod
            return 80 if x == 0 else ((x & -x).bit_length() - 1)

        alpha, beta = v2i(Pv(u - 1)), v2i(Pv(-u - 1))
        if max(alpha, beta) > 60:
            continue
        for a in range(0, 7):
            got = lattice_exponents(C0, C1, r, a)
            if C0 % 4 == 0:
                want = rule_factors(alpha, beta, None, a) if a <= 1 or alpha >= 2 else None
            else:
                ell = sum(got)
                want = (ell // 2, (ell + 1) // 2)  # Eisenstein shape
            checked += 1
            if tuple(sorted(got)) != tuple(want):
                fails += 1
    return checked, fails


# ------------------------------------------------------------------ main
def main():
    quick = "--quick" in sys.argv
    BOUND = 300 if quick else 560
    out = {}

    # 0. Reproduce the hand-checked numbers in the notes.
    t0 = time.time()
    known = {}
    for (q, d, r) in [(3, 23, 1), (3, 7, 1), (11, 263, 1), (11, 263, 3)]:
        B1, Bm1, Bi = shortcut_values(q, d, r)
        known[f"{q},{d},r={r}"] = {"B1": str(B1), "B-1": str(Bm1), "Bi": f"{Bi[0]} + {Bi[1]}i"}
    out["reproduced_values"] = known
    print("Reproduced values from the notes:")
    for k, v in known.items():
        print(f"  {k}: {v}")

    # 1. Lattice algebra behind rule (9): exhaustive-style random test.
    checked, fails = lattice_rule_check(2000 if quick else 6000)
    out["lattice_check"] = {"cases": checked, "failures": fails}
    print(f"\nLattice rule check: {checked} (C0, C1, r, a) cases, {fails} failures")

    # 2. Scan the family with the shortcut.
    Q = [p for p in primes_upto(BOUND) if p % 8 == 3]
    Dd = [p for p in primes_upto(BOUND) if p % 16 == 7]
    pairs = [(q, d) for q in Q for d in Dd if q != d]
    scan = []
    t_scan = time.time()
    for (q, d) in pairs:
        B1, Bm1, Bi = shortcut_values(q, d, 1)
        alpha, beta = v2(B1), v2(Bm1)
        nBi = v2(Bi[0] ** 2 + Bi[1] ** 2)
        scan.append(dict(q=q, d=d, selected=(d % q == q - 1), alpha=alpha, beta=beta, nBi=nBi))
    t_scan = time.time() - t_scan
    out["scan"] = scan
    sel = [s for s in scan if s["selected"]]
    cat_all = [s for s in scan if s["alpha"] >= 2 and max(s["alpha"], s["beta"]) <= 3]
    cat_per = [s for s in scan if s["alpha"] >= 2 and max(s["alpha"], s["beta"]) >= 4]
    cat_eis = [s for s in scan if s["alpha"] == 1]
    summary = {
        "pairs": len(scan), "bound": BOUND, "scan_seconds": round(t_scan, 2),
        "alpha>=2 & both<=3 (weight one decides all weights, all layers)": len(cat_all),
        "alpha>=2 & some>=4 (two values per weight, all layers)": len(cat_per),
        "alpha=1 (three values per weight, all layers)": len(cat_eis),
        "alpha=1 implies beta=1": all(s["beta"] == 1 for s in cat_eis),
        "alpha>=2 implies v2(N(B_i))=2": all(s["nBi"] == 2 for s in scan if s["alpha"] >= 2),
        "selected pairs (d = -1 mod q)": len(sel),
        "selected pairs all have alpha,beta>=2": all(min(s["alpha"], s["beta"]) >= 2 for s in sel),
    }
    out["scan_summary"] = summary
    print(f"\nScan of {len(scan)} pairs (q, d < {BOUND}) in {t_scan:.1f}s:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    # 3. Validate the shortcut against the slow route at weight one, layers 0..4.
    rng = random.Random(1)
    A = 4
    pool = sorted(scan, key=lambda s: s["q"] * s["d"])
    sample = pool[:40] + rng.sample(pool[40:], min(20, max(0, len(pool) - 40)))
    sample += [s for s in sel if s not in sample][:20]
    agree = disagree = 0
    t_fast = t_slow = 0.0
    bad = []
    for s in sample:
        q, d = s["q"], s["d"]
        ta = time.time()
        B1, Bm1, Bi = shortcut_values(q, d, 1)
        al, be, nb = v2(B1), v2(Bm1), v2(Bi[0] ** 2 + Bi[1] ** 2)
        pred = [sum(rule_factors(al, be, nb, a)) for a in range(A + 1)]
        t_fast += time.time() - ta
        tb = time.time()
        slow = slow_orders(q, d, 1, A)
        t_slow += time.time() - tb
        if pred == slow:
            agree += 1
        else:
            disagree += 1
            bad.append(dict(q=q, d=d, pred=pred, slow=slow))
    out["validation_r1"] = dict(pairs=len(sample), layers=f"0..{A}", agree=agree,
                                disagree=disagree, bad=bad, fast_seconds=round(t_fast, 2),
                                slow_seconds=round(t_slow, 2))
    print(f"\nWeight 1, layers 0..{A}: shortcut vs slow route on {len(sample)} pairs: "
          f"{agree} agree, {disagree} disagree")
    print(f"  time: shortcut {t_fast:.2f}s total, slow route {t_slow:.2f}s total")

    # 4. Weight test: do weight-one valuations in {2,3} persist at r = 3, 5?
    small = [s for s in cat_all if s["q"] * s["d"] <= (6000 if quick else 20000)]
    wt_ok = wt_bad = 0
    wt_examples = []
    for s in small:
        q, d = s["q"], s["d"]
        for r in (3, 5):
            B1, Bm1, _ = shortcut_values(q, d, r)
            if (v2(B1), v2(Bm1)) == (s["alpha"], s["beta"]):
                wt_ok += 1
            else:
                wt_bad += 1
                wt_examples.append(dict(q=q, d=d, r=r, got=(v2(B1), v2(Bm1))))
    # and the counterexample class: some valuation >= 4 at r = 1 can move
    moved = []
    for s in [x for x in cat_per if x["q"] * x["d"] <= (6000 if quick else 20000)][:12]:
        B1, Bm1, _ = shortcut_values(s["q"], s["d"], 3)
        moved.append(dict(q=s["q"], d=s["d"], r1=(s["alpha"], s["beta"]), r3=(v2(B1), v2(Bm1))))
    out["weight_test"] = dict(pairs=len(small), checks=wt_ok + wt_bad, held=wt_ok,
                              failed=wt_bad, failures=wt_examples, high_valuation_examples=moved)
    print(f"\nWeight test (both weight-one valuations in {{2,3}}): {len(small)} pairs, "
          f"r = 3 and 5: {wt_ok} held, {wt_bad} failed")
    print("  pairs with a valuation >= 4 at r=1, compared at r=3:", moved[:6])

    # 5. Slow check at weight 3 too, for a few small pairs (layers 0..3).
    w3 = []
    for s in pool[:8]:
        q, d = s["q"], s["d"]
        B1, Bm1, Bi = shortcut_values(q, d, 3)
        al, be, nb = v2(B1), v2(Bm1), v2(Bi[0] ** 2 + Bi[1] ** 2)
        pred = [sum(rule_factors(al, be, nb, a)) for a in range(4)]
        slow = slow_orders(q, d, 3, 3)
        w3.append(dict(q=q, d=d, pred=pred, slow=slow, agree=pred == slow))
    out["validation_r3"] = w3
    print(f"\nWeight 3, layers 0..3: {sum(x['agree'] for x in w3)}/{len(w3)} agree")

    # 6. What the shortcut gives that the slow route cannot reach.
    deep = {}
    for (q, d) in [(3, 23), (11, 263), (3, 7)]:
        B1, Bm1, Bi = shortcut_values(q, d, 1)
        al, be, nb = v2(B1), v2(Bm1), v2(Bi[0] ** 2 + Bi[1] ** 2)
        deep[f"{q},{d}"] = {a: rule_factors(al, be, nb, a) for a in (0, 1, 2, 10, 100, 1000)}
    out["deep_layers"] = deep
    print("\nInvariant-factor exponents at deep layers (weight 1), from the shortcut alone:")
    for k, v in deep.items():
        print(f"  ({k}):", v)

    out["total_seconds"] = round(time.time() - t0, 1)
    with open("tower_shortcut_results.json", "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(f"\nDone in {out['total_seconds']}s. Results: tower_shortcut_results.json")


if __name__ == "__main__":
    main()
