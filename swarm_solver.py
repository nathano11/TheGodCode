#!/usr/bin/env python3
"""One swarm engine, any problem: dissolve into mutants, consolidate into one champion, repeat.

A problem supplies only three things: how to make DNA, how to mutate it, and a scorer
(lower is better). The engine is identical for every problem. Each one is also run against a
budget-matched random-search control, and judged on data the engine never trained on where
that makes sense.

  1. formula discovery: find the lever's digit law from the raw digit sequence (no hints)
  2. routing: a 40-city tour
  3. no structure: hunt for SHA-256 outputs with many leading zero bits
"""
import hashlib
import json
import math
import random
import statistics
import time


# ------------------------------------------------------------- the engine
def evolve(init, mutate, score, budget, rng, swarm=32):
    """Dissolve into `swarm` mutants of the champion, consolidate into the single best,
    repeat until the evaluation budget is spent. Ties go to the newcomer (neutral drift)."""
    champ = init(rng)
    best = score(champ)
    evals, history = 1, [(1, best)]
    while evals + swarm <= budget:
        mutants = [mutate(champ, rng) for _ in range(swarm)]
        scored = [(score(m), i, m) for i, m in enumerate(mutants)]
        evals += swarm
        s, _, m = min(scored)
        if s <= best:
            if s < best:
                history.append((evals, s))
            champ, best = m, s
    return champ, best, evals, history


def random_search(init, score, budget, rng):
    best, champ = math.inf, None
    for _ in range(budget):
        x = init(rng)
        s = score(x)
        if s < best:
            best, champ = s, x
    return champ, best


# ------------------------------------------- problem 1: formula discovery
# The lever's correct-digit counts from tonight's 2-adic secant run (lever_secant.py, trial 0).
SEQ = [2, 3, 7, 12, 21, 35, 58, 95, 155, 252, 409, 663, 1074, 1739, 2815]
ROWS = [(SEQ[i], SEQ[i - 1], SEQ[i + 1]) for i in range(1, len(SEQ) - 1)]  # (now, before, next)
TRAIN, HELD = ROWS[:7], ROWS[7:]          # held-out rows are bigger: extrapolation
OPS = "+-*"


def rand_tree(rng, depth=3):
    if depth == 0 or rng.random() < 0.3:
        r = rng.random()
        return ("now",) if r < 0.35 else ("before",) if r < 0.7 else ("c", rng.randint(0, 3))
    return (rng.choice(OPS), rand_tree(rng, depth - 1), rand_tree(rng, depth - 1))


def ev(t, now, before):
    k = t[0]
    if k == "now":
        return now
    if k == "before":
        return before
    if k == "c":
        return t[1]
    x, y = ev(t[1], now, before), ev(t[2], now, before)
    return x + y if k == "+" else x - y if k == "-" else x * y


def paths(t, p=()):
    yield p
    if t[0] in OPS:
        yield from paths(t[1], p + (1,))
        yield from paths(t[2], p + (2,))


def get(t, p):
    for i in p:
        t = t[i]
    return t


def put(t, p, sub):
    if not p:
        return sub
    lst = list(t)
    lst[p[0]] = put(t[p[0]], p[1:], sub)
    return tuple(lst)


def size(t):
    return 1 if t[0] not in OPS else 1 + size(t[1]) + size(t[2])


def show(t):
    k = t[0]
    if k in ("now", "before"):
        return k
    if k == "c":
        return str(t[1])
    return f"({show(t[1])} {k} {show(t[2])})"


def mutate_tree(t, rng):
    p = rng.choice(list(paths(t)))
    node = get(t, p)
    r = rng.random()
    if node[0] == "c" and r < 0.5:
        return put(t, p, ("c", max(0, node[1] + rng.choice((-1, 1)))))
    if node[0] in OPS and r < 0.3:
        return put(t, p, (rng.choice(OPS),) + node[1:])
    new = put(t, p, rand_tree(rng, 2))
    return new if size(new) <= 25 else t


def err(t, rows):
    return sum(abs(ev(t, a, b) - c) for a, b, c in rows) / len(rows)


def score_tree(t):
    return err(t, TRAIN) + 0.01 * size(t)   # small parsimony pressure against bloat


# --------------------------------------------------- problem 2: routing
def make_cities(seed, n=40):
    r = random.Random(seed)
    return [(r.random(), r.random()) for _ in range(n)]


def tour_len(t, pts):
    return sum(math.dist(pts[t[i]], pts[t[(i + 1) % len(t)]]) for i in range(len(t)))


def two_opt(t, rng):
    i, j = sorted(rng.sample(range(len(t)), 2))
    return t[:i] + t[i:j + 1][::-1] + t[j + 1:]


def nearest_neighbour(pts):
    left, tour = set(range(1, len(pts))), [0]
    while left:
        nxt = min(left, key=lambda j: math.dist(pts[tour[-1]], pts[j]))
        tour.append(nxt)
        left.remove(nxt)
    return tour


# ------------------------------------------------ problem 3: no structure
def zeros(x):
    h = int.from_bytes(hashlib.sha256(x.to_bytes(8, "little")).digest(), "big")
    return 256 - h.bit_length()


def flip(x, rng):
    for _ in range(rng.randint(1, 3)):
        x ^= 1 << rng.randrange(64)
    return x


# ------------------------------------------------------------------ run
def main():
    t0, out = time.time(), {}

    print("1. FORMULA DISCOVERY: the lever's digit law from raw numbers", flush=True)
    found, rnd_found, rows = 0, 0, []
    for seed in range(8):
        rng = random.Random(seed)
        champ, best, evals, hist = evolve(rand_tree, mutate_tree, score_tree, 40000, rng)
        held = err(champ, HELD)
        rc, _ = random_search(rand_tree, score_tree, 40000, random.Random(100 + seed))
        rheld = err(rc, HELD)
        found += held == 0
        rnd_found += rheld == 0
        rows.append(dict(seed=seed, swarm_formula=show(champ), swarm_heldout_error=held,
                         random_formula=show(rc), random_heldout_error=rheld))
        print(f"  seed {seed}: swarm -> next = {show(champ)}  (held-out error {held:g})  |  "
              f"random -> {show(rc)} (held-out error {rheld:g})", flush=True)
    out["formula"] = dict(runs=rows, swarm_exact=found, random_exact=rnd_found, budget=40000)
    print(f"  exact law on unseen rows: swarm {found}/8, random search {rnd_found}/8\n", flush=True)

    print("2. ROUTING: 40 cities", flush=True)
    res = []
    for seed in range(5):
        pts = make_cities(seed)
        n = len(pts)

        def init(rng):
            t = list(range(n))
            rng.shuffle(t)
            return t

        def score(t):
            return tour_len(t, pts)

        _, best, _, _ = evolve(init, two_opt, score, 20000, random.Random(seed))
        _, rbest = random_search(init, score, 20000, random.Random(50 + seed))
        nn = tour_len(nearest_neighbour(pts), pts)
        res.append(dict(seed=seed, swarm=round(best, 3), random=round(rbest, 3), nearest=round(nn, 3)))
        print(f"  map {seed}: swarm {best:.3f} | random search {rbest:.3f} | "
              f"nearest-neighbour heuristic {nn:.3f}", flush=True)
    out["routing"] = res
    print(f"  swarm beat random search on {sum(r['swarm'] < r['random'] for r in res)}/5 maps, "
          f"and the hand heuristic on {sum(r['swarm'] < r['nearest'] for r in res)}/5\n", flush=True)

    print("3. NO STRUCTURE: SHA-256 leading zero bits, 200,000 tries each", flush=True)
    sw, rs = [], []
    for seed in range(6):
        _, b, _, _ = evolve(lambda r: r.getrandbits(64), flip, lambda x: -zeros(x), 200000,
                            random.Random(seed))
        _, rb = random_search(lambda r: r.getrandbits(64), lambda x: -zeros(x), 200000,
                              random.Random(70 + seed))
        sw.append(-b)
        rs.append(-rb)
    out["hash"] = dict(swarm=sw, random=rs, swarm_mean=statistics.mean(sw),
                       random_mean=statistics.mean(rs), expected_by_luck=round(math.log2(200000), 1))
    print(f"  swarm best zero bits per run {sw} (mean {statistics.mean(sw):.1f})")
    print(f"  random search             {rs} (mean {statistics.mean(rs):.1f})")
    print(f"  pure luck predicts about log2(200000) = {math.log2(200000):.1f}\n", flush=True)

    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open("/home/claude/swarm_solver_results.json", "w"), indent=1)
    print(f"done in {out['seconds']}s")


if __name__ == "__main__":
    main()
