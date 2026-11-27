#!/usr/bin/env python3
"""A neural brain that learns which arm to use, online, from numbers rather than text.

Each episode a fresh problem arrives from a shuffled stream of three families:
  smooth root   find the 2-adic root of x^3 + x + c to 64 digits (tower AND smooth)
  tower puzzle  invert T(x) = x XOR ((x*x) | 5) mod 2^64 (tower, but not smooth: XOR breaks it)
  SHA           find a SHA-256 input with 12 leading zero bits (no tower, no smoothness)
Arms: random, flat swarm, tower, lever (2 parents), stacked lever (5 parents). Cost = function
evaluations until success (capped at CAP, which counts as failure).

Senses (paid for in evaluations): does f(x) mod 2^8 depend only on x mod 2^8 (the clock layers)?
Are second differences 2-adically small (smoothness)? The brain is a small neural network mapping
those numbers to a predicted log-cost per arm; it picks the cheapest, explores a little, and after
every episode updates its weights from the cost it actually paid (it never stops learning).
Scored against every fixed arm and against the per-episode oracle (best arm in hindsight).
"""
import hashlib
import json
import math
import random
import statistics
import sys

import numpy as np

sys.path.insert(0, "/home/claude")
import lever_battle as lb  # noqa: E402

K, CAP, SHA_TARGET = 64, 20000, 12
ARMS = ["random", "swarm", "tower", "lever", "stacked lever"]


def v2(x, cap):
    x %= 1 << cap
    return cap if x == 0 else (x & -x).bit_length() - 1


class Problem:
    def __init__(self, family, rng):
        self.family, self.evals = family, 0
        if family == "smooth root":
            self.c = 2 * rng.getrandbits(K + 32)
        elif family == "tower puzzle":
            self.y = rng.getrandbits(K)
        self.target = SHA_TARGET if family == "SHA" else K

    def value(self, x):                      # one evaluation; a number for the senses and levers
        self.evals += 1
        if self.family == "smooth root":
            m = 1 << lb.N
            return (pow(x, 3, m) + x + self.c) % m
        if self.family == "tower puzzle":
            x &= (1 << K) - 1
            return ((x ^ ((x * x) | 5)) ^ self.y) % (1 << K)
        return int.from_bytes(hashlib.sha256((x % (1 << 256)).to_bytes(32, "little")).digest(), "big")

    def digits(self, val):
        if self.family == "SHA":
            return 256 - val.bit_length()
        return v2(val, K + 32)

    def solved(self, val):
        return self.digits(val) >= self.target


# ------------------------------------------------------------------- the arms
def arm_random(p, rng):
    while p.evals < CAP:
        if p.solved(p.value(rng.getrandbits(256 if p.family == "SHA" else K))):
            return p.evals
    return CAP


def arm_swarm(p, rng, swarm=16):
    bits = 256 if p.family == "SHA" else K
    x = rng.getrandbits(bits)
    v = p.value(x)
    best = p.digits(v)
    while p.evals + swarm <= CAP:
        if best >= p.target:
            return p.evals
        cands = []
        for _ in range(swarm):
            y = x ^ (1 << rng.randrange(bits))
            vy = p.value(y)
            cands.append((p.digits(vy), y))
        d, y = max(cands)
        if d >= best:
            best, x = d, y
    return CAP if best < p.target else p.evals


def arm_tower(p, rng):
    x = 0
    for k in range(p.target):                # climb the clock layers: fix bit k, never revisit
        if p.digits(p.value(x)) < k + 1:
            x ^= 1 << k
            if p.digits(p.value(x)) < k + 1:
                return CAP                   # the layers did not hold
        if p.evals >= CAP:
            return CAP
    return p.evals if p.solved(p.value(x)) else CAP


def arm_lever(p, rng, parents):
    if p.family == "SHA":
        return CAP                           # nothing smooth to lean on
    pts = [(x, p.value(x)) for x in (0, 2)]
    while p.evals < min(CAP, 400):
        if any(p.solved(v) for _, v in pts):
            return p.evals
        nx = lb.lagrange_zero([(x, v & lb.MASK) for x, v in pts[-parents:]])
        if nx is None:
            return CAP
        pts.append((nx, p.value(nx)))
    return CAP


def run_arm(name, family, seed):
    p = Problem(family, random.Random(seed))
    rng = random.Random(seed + 1)
    if name == "random":
        return arm_random(p, rng)
    if name == "swarm":
        return arm_swarm(p, rng)
    if name == "tower":
        return arm_tower(p, rng)
    return arm_lever(p, rng, 2 if name == "lever" else 5)


# ------------------------------------------------------------------ the senses
def senses(family, seed):
    """A few paid probes; returns (features, evaluations spent)."""
    p = Problem(family, random.Random(seed))
    rng = random.Random(seed + 7)
    layers = 0
    for _ in range(4):                       # clock layers: same low 8 bits in, same low 8 bits out?
        x = rng.getrandbits(K)
        y = x ^ (rng.getrandbits(K - 8) << 8)
        layers += (p.value(x) - p.value(y)) % 256 == 0
    smooth = 0
    for j in (6, 10, 14):                    # second differences shrink like h^2 when smooth
        x, h = 2 * rng.getrandbits(K - 1), 1 << j
        d2 = p.value(x + 2 * h) - 2 * p.value(x + h) + p.value(x)
        smooth += v2(d2, 64) >= 2 * j
    return np.array([layers / 4, smooth / 3, 1.0]), p.evals


# ------------------------------------------------------------------ the brain
class Brain:
    def __init__(self, seed=0, hidden=16, lr=0.05):
        r = np.random.default_rng(seed)
        self.W1 = r.normal(0, 0.5, (3, hidden))
        self.W2 = r.normal(0, 0.5, (hidden, len(ARMS)))
        self.b2 = np.full(len(ARMS), math.log(CAP) / 2)
        self.lr = lr

    def predict(self, f):
        h = np.tanh(f @ self.W1)
        return h, h @ self.W2 + self.b2      # predicted log-cost per arm

    def learn(self, f, arm, logcost):        # update only the arm we actually tried (bandit)
        h, pred = self.predict(f)
        err = pred[arm] - logcost
        g_h = err * self.W2[:, arm] * (1 - h ** 2)
        self.W2[:, arm] -= self.lr * err * h
        self.b2[arm] -= self.lr * err
        self.W1 -= self.lr * np.outer(f, g_h)


def main():
    stream = random.Random(42)
    brain, rows = Brain(), []
    episodes = 300
    for ep in range(episodes):
        family = stream.choice(["smooth root", "tower puzzle", "SHA"])
        seed = 10_000 + ep * 13
        f, probe_cost = senses(family, seed)
        _, pred = brain.predict(f)
        eps = max(0.05, 0.4 * (1 - ep / 150))
        arm = stream.randrange(len(ARMS)) if stream.random() < eps else int(np.argmin(pred))
        cost = run_arm(ARMS[arm], family, seed)
        brain.learn(f, arm, math.log(cost))
        allc = {a: run_arm(a, family, seed) for a in ARMS}   # for scoring only, never shown to the brain
        rows.append(dict(ep=ep, family=family, arm=ARMS[arm], brain=cost + probe_cost,
                         oracle=min(allc.values()), **{f"fixed {a}": c for a, c in allc.items()}))

    def window(lo, hi, key):
        return statistics.mean(r[key] for r in rows[lo:hi])

    print("average evaluations per problem (lower is better)")
    print("episodes | brain (incl. senses) | oracle | best fixed arm")
    for lo in range(0, episodes, 50):
        fixed = {a: window(lo, lo + 50, f"fixed {a}") for a in ARMS}
        best_a = min(fixed, key=fixed.get)
        print(f"{lo + 1:3d}-{lo + 50:3d} | {window(lo, lo + 50, 'brain'):20.0f} | "
              f"{window(lo, lo + 50, 'oracle'):6.0f} | {best_a} {fixed[best_a]:.0f}")
    print("\nwhat the brain picks now, by family (last 100 episodes):")
    for fam in ["smooth root", "tower puzzle", "SHA"]:
        picks = [r["arm"] for r in rows[-100:] if r["family"] == fam]
        top = max(set(picks), key=picks.count)
        print(f"  {fam:12s}: {top} ({picks.count(top)}/{len(picks)})")
    print("\nfixed arms, last 100 episodes:",
          {a: round(window(200, 300, f"fixed {a}")) for a in ARMS})
    json.dump(rows, open("/home/claude/brain_arms_results.json", "w"))


if __name__ == "__main__":
    main()
