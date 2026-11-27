#!/usr/bin/env python3
"""Break apart, come back together: decentralized brains vs one brain vs isolated brains.

Four copies of the brain each learn on their own problem stream (break apart). Every 15
episodes their weights are averaged into one brain, which is handed back to all four (come back
together). Compared with: four isolated brains that never merge, and one central brain that
sees all 300 problems in sequence. Same 300 problems in total. Each final brain is judged greedily
on 60 fresh problems none of them trained on. Wall time: the four run in parallel, so the
decentralized team needs 75 steps where the central brain needs 300.
"""
import json
import math
import random
import statistics
import sys

import numpy as np

sys.path.insert(0, "/home/claude")
import brain_arms as ba  # noqa: E402

FAMS = ["smooth root", "tower puzzle", "SHA"]


def table(problems):
    """Cost of every arm on every problem, plus the senses (computed once, then looked up)."""
    out = []
    for fam, seed in problems:
        f, probe = ba.senses(fam, seed)
        out.append(dict(fam=fam, f=f, probe=probe,
                        cost=[ba.run_arm(a, fam, seed) for a in ba.ARMS]))
    return out


def train(brain, stream, rng, horizon):
    for i, t in enumerate(stream):
        _, pred = brain.predict(t["f"])
        eps = max(0.05, 0.4 * (1 - i / horizon))
        arm = rng.randrange(len(ba.ARMS)) if rng.random() < eps else int(np.argmin(pred))
        brain.learn(t["f"], arm, math.log(t["cost"][arm]))


def judge(brain, held):
    tot = []
    for t in held:
        _, pred = brain.predict(t["f"])
        tot.append(t["cost"][int(np.argmin(pred))] + t["probe"])
    return statistics.mean(tot)


def average(brains):
    m = ba.Brain()
    m.W1 = np.mean([b.W1 for b in brains], axis=0)
    m.W2 = np.mean([b.W2 for b in brains], axis=0)
    m.b2 = np.mean([b.b2 for b in brains], axis=0)
    return m


def clone(b):
    c = ba.Brain()
    c.W1, c.W2, c.b2 = b.W1.copy(), b.W2.copy(), b.b2.copy()
    return c


def main():
    gen = random.Random(77)
    train_probs = [(gen.choice(FAMS), 50_000 + 17 * i) for i in range(300)]
    held_probs = [(FAMS[i % 3], 90_000 + 31 * i) for i in range(60)]
    print("computing every arm's cost on 360 problems (lookup table)...", flush=True)
    val_probs = [(FAMS[i % 3], 70_000 + 23 * i) for i in range(30)]
    T, H, V = table(train_probs), table(held_probs), table(val_probs)
    oracle = statistics.mean(min(t["cost"]) + t["probe"] for t in H)
    results = {"isolated": [], "decentralized": [], "verified merge": [], "central": []}
    for rep in range(5):
        rng = random.Random(rep)
        order = list(range(300))
        rng.shuffle(order)
        streams = [[T[j] for j in order[k::4]] for k in range(4)]     # 75 problems each

        iso = [ba.Brain(seed=0) for _ in range(4)]
        for b, s in zip(iso, streams):
            train(b, s, random.Random(rep * 10 + 1), 37)
        results["isolated"].append(statistics.mean(judge(b, H) for b in iso))

        team = [ba.Brain(seed=0) for _ in range(4)]
        for start in range(0, 75, 15):                                  # 5 rounds
            for k, b in enumerate(team):
                train(b, streams[k][start:start + 15], random.Random(rep * 100 + start + k), 37)
            merged = average(team)                                      # come back together
            team = [clone(merged) for _ in range(4)]                    # everyone gets the wisdom
        results["decentralized"].append(judge(merged, H))

        team = [ba.Brain(seed=0) for _ in range(4)]                     # same, but the merge is
        for start in range(0, 75, 15):                                  # checked before it is trusted
            for k, b in enumerate(team):
                train(b, streams[k][start:start + 15], random.Random(rep * 100 + start + k), 37)
            merged = average(team)
            best = min([merged] + team, key=lambda b: judge(b, V))      # Heaven: verify, then seal
            team = [clone(best) for _ in range(4)]
        results["verified merge"].append(judge(best, H))

        cen = ba.Brain(seed=0)
        train(cen, [T[j] for j in order], random.Random(rep * 7 + 3), 150)
        results["central"].append(judge(cen, H))
        print(f"rep {rep}: isolated {results['isolated'][-1]:.0f}  decentralized "
              f"{results['decentralized'][-1]:.0f}  verified merge {results['verified merge'][-1]:.0f}  "
              f"central {results['central'][-1]:.0f}", flush=True)

    print(f"\nheld-out average evaluations per problem (oracle incl. senses: {oracle:.0f})")
    for k, v in results.items():
        steps = {"isolated": 75, "decentralized": 75, "verified merge": 75, "central": 300}[k]
        print(f"  {k:14s} {statistics.mean(v):7.0f}   (wall-time steps: {steps})")
    fixed = {a: statistics.mean(t["cost"][i] for t in H) for i, a in enumerate(ba.ARMS)}
    best = min(fixed, key=fixed.get)
    print(f"  best single fixed arm: {best} {fixed[best]:.0f}")
    json.dump(dict(results=results, oracle=oracle, fixed=fixed),
              open("/home/claude/fed_brains_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
