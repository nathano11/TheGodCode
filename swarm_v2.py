#!/usr/bin/env python3
"""Swarm v2: the same search problem attacked by every mode, every answer checked by a verifier.

Modes
  random        blind guessing
  flat swarm    v1: flip bits, consolidate the best, repeat
  tower         clock arithmetic: fix the answer mod 2, then lift to mod 4, mod 8, ...
                (the tower's restriction property: lower layers never change when you climb)
  lever         2-parent secant: each estimate built from the last two (golden-ratio growth)
  stacked lever 5-parent inverse interpolation (growth heading toward 2)
  bridge        two loops on the two zeros of one function, each using the other (two eyes)
Verifier: every final answer is re-checked by independent code (Verified / Disputed).

Problems
  A. the 2-adic root of x^3 + x + c, to 256 binary digits (tower-shaped: odd derivative at the
     root, so each layer has exactly one way up)
  B. both zeros of Phi(T) = P(T) U(T) from tonight's lever battle (the bridge problem)
  C. control: SHA-256 with as many leading zero bits as possible (no tower, no smoothness)
"""
import hashlib
import json
import random
import statistics
import sys
import time

sys.path.insert(0, "/home/claude")
import lever_battle as lb  # noqa: E402  (2-adic interpolation at 4096-bit precision)

K = 256
MOD_K = 1 << K


def v2(x, cap):
    x %= 1 << cap
    return cap if x == 0 else (x & -x).bit_length() - 1


# ---------------------------------------------------------------- problem A
class Cubic:
    """Find the even 2-adic root of x^3 + x + c (c even). The root is irrational in Z_2."""

    def __init__(self, rng):
        self.c = 2 * rng.getrandbits(K + 64)
        self.evals = 0

    def f(self, x, bits=K + 64):
        self.evals += 1
        m = 1 << bits
        return (pow(x, 3, m) + x + self.c) % m

    def digits(self, x):                       # correct low bits (f' is odd at the root)
        return v2(self.f(x), K + 64)

    def verify(self, x):                       # independent check, not counted
        return "Verified" if (x * x * x + x + self.c) % MOD_K == 0 else "Disputed"


def a_random(budget, rng):
    p = Cubic(rng)
    best, bx = -1, 0
    while p.evals < budget:
        x = rng.getrandbits(K)
        d = p.digits(x)
        if d > best:
            best, bx = d, x
        if best >= K:
            break
    return p, bx, best


def a_flat(budget, rng, swarm=32):
    p = Cubic(rng)
    x = rng.getrandbits(K)
    best = p.digits(x)
    while best < K and p.evals + swarm <= budget:
        cands = []
        for _ in range(swarm):
            y = x ^ (1 << rng.randrange(K))
            if rng.random() < 0.5:
                y ^= 1 << rng.randrange(K)
            cands.append((p.digits(y), y))
        d, y = max(cands)
        if d >= best:
            best, x = d, y
    return p, x, best


def a_tower(rng):
    p = Cubic(rng)
    x = 0                                      # layer 1: the root is even
    for k in range(1, K):                      # lift: exactly one of x, x + 2^k works mod 2^(k+1)
        if p.f(x, k + 1) != 0:
            x += 1 << k
    return p, x, p.digits(x)


def a_lever(rng, parents):
    p = Cubic(rng)
    pts = [(x, p.f(x, lb.N)) for x in (0, 2)]          # two starting guesses, 1 correct bit
    while max(v2(fx, K + 64) for _, fx in pts) < K and p.evals < 200:
        nx = lb.lagrange_zero(pts[-parents:])
        if nx is None:
            nx = lb.lagrange_zero(pts[-2:])
        if nx is None:
            break
        pts.append((nx, p.f(nx, lb.N)))
    x, fx = max(pts, key=lambda t: v2(t[1], K + 64))
    return p, x, v2(fx, K + 64)


# ---------------------------------------------------------------- problem C
def sha_zeros(x):
    h = int.from_bytes(hashlib.sha256(x.to_bytes(32, "little")).digest(), "big")
    return 256 - h.bit_length()


def c_random(budget, rng):
    return max(sha_zeros(rng.getrandbits(256)) for _ in range(budget))


def c_flat(budget, rng, swarm=32):
    x = rng.getrandbits(256)
    best, n = sha_zeros(x), 1
    while n + swarm <= budget:
        cands = [(sha_zeros(y), y) for y in (x ^ (1 << rng.randrange(256)) for _ in range(swarm))]
        n += swarm
        d, y = max(cands)
        if d >= best:
            best, x = d, y
    return best


def c_tower(budget, rng):
    """Try to lift: fix input bits from the bottom, keeping whichever choice gives more leading
    zeros so far. With no restriction property there is nothing for the layers to hold."""
    best, n = 0, 0
    while n < budget:
        x, level_best = rng.getrandbits(256), 0
        for k in range(256):
            if n >= budget:
                break
            a, b = sha_zeros(x & ~(1 << k)), sha_zeros(x | (1 << k))
            n += 2
            x = x | (1 << k) if b > a else x & ~(1 << k)
            level_best = max(level_best, a, b)
        best = max(best, level_best)
    return best


def main():
    t0, out = time.time(), {}
    seeds = range(5)

    print("A. 2-adic root of x^3 + x + c, 256 digits (evaluations to a verified answer)", flush=True)
    rowsA = {}
    for name, run in [("random", lambda r: a_random(200000, r)),
                      ("flat swarm", lambda r: a_flat(400000, r)),
                      ("tower", a_tower),
                      ("lever (2 parents)", lambda r: a_lever(r, 2)),
                      ("stacked lever (5)", lambda r: a_lever(r, 5))]:
        res = []
        for s in seeds:
            p, x, d = run(random.Random(100 + s))
            res.append(dict(evals=p.evals, digits=min(d, K), verdict=p.verify(x) if d >= K else "Pending"))
        rowsA[name] = res
        ev = statistics.mean(r["evals"] for r in res)
        dg = statistics.mean(r["digits"] for r in res)
        verdicts = sorted({r["verdict"] for r in res})
        print(f"  {name:18s} evals {ev:9.0f}   digits reached {dg:6.1f}/256   {verdicts}", flush=True)
    out["A"] = rowsA

    print("\nB. both zeros of Phi = P U, 96 digits each (lever battle genomes, 10 fresh problems)",
          flush=True)
    probs = [lb.make_problem(random.Random(500 + i)) for i in range(10)]
    rowsB = {}
    for name, g in [("lever, no bridge", "AAAA"), ("lever + bridge (two eyes)", "AACA"),
                    ("stacked + bridge (battle champion)", "GACA")]:
        s = lb.score(g, probs)
        rowsB[name] = s
        print(f"  {name:36s} evals {s['evals']:.1f}", flush=True)
    out["B"] = rowsB

    print("\nC. control: SHA-256 leading zero bits, 60,000 hashes each", flush=True)
    rowsC = {}
    for name, run in [("random", c_random), ("flat swarm", c_flat), ("tower", c_tower)]:
        vals = [run(60000, random.Random(900 + s)) for s in seeds]
        rowsC[name] = vals
        print(f"  {name:10s} {vals}  mean {statistics.mean(vals):.1f}", flush=True)
    out["C"] = rowsC
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open("/home/claude/swarm_v2_results.json", "w"), indent=1)
    print(f"\ndone in {out['seconds']}s")


if __name__ == "__main__":
    main()
