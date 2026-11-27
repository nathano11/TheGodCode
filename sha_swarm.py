#!/usr/bin/env python3
"""Swarm vs reduced-round SHA-256: how many rounds can the right DNA crack?

Task: near-collisions. Fix a random message M1; search for M2 != M1 whose R-step SHA-256
compression output differs from M1's in as few bits as possible. 0 bits = a real collision.
Below 16 steps collisions are trivial (some message words are never read), so those rows are
marked trivial. From 16 steps on, every word is in play; 64 steps is the real SHA-256.

The searcher is an organism whose every knob is DNA: bits flipped per mutation, a per-word
focus profile (which of the 16 message words to poke), swarm size, whether ties are accepted,
and a restart rate. A DNA battle evolves the searcher at 20 steps on fresh messages each
generation; then the champion races the default swarm and plain random search everywhere.
Budget is counted in compression-function calls, the same for every method.
"""
import hashlib
import json
import random
import statistics
import struct
import time

M32 = 0xFFFFFFFF
K = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]
IV = (0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19)


def rotr(x, n):
    return ((x >> n) | (x << (32 - n))) & M32


def compress(words, R):
    W = list(words)
    for t in range(16, R):
        x, y = W[t - 15], W[t - 2]
        s0 = rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)
        s1 = rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10)
        W.append((W[t - 16] + s0 + W[t - 7] + s1) & M32)
    a, b, c, d, e, f, g, h = IV
    for t in range(R):
        S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
        ch = (e & f) ^ ((~e & M32) & g)
        T1 = (h + S1 + ch + K[t] + W[t]) & M32
        S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
        maj = (a & b) ^ (a & c) ^ (b & c)
        h, g, f, e, d, c, b, a = g, f, e, (d + T1) & M32, c, b, a, (T1 + S0 + maj) & M32
    return tuple((x + y) & M32 for x, y in zip((a, b, c, d, e, f, g, h), IV))


def self_test():
    block = [0x61626380] + [0] * 14 + [24]           # "abc", padded to one block
    got = b"".join(struct.pack(">I", x) for x in compress(block, 64)).hex()
    assert got == hashlib.sha256(b"abc").hexdigest(), "SHA-256 implementation is wrong"


def dist(h1, h2):
    return sum((x ^ y).bit_count() for x, y in zip(h1, h2))


# ---------------------------------------------------------------- organisms
DEFAULT = dict(flips=1, focus=[1] * 16, swarm=32, ties=True, restart=0.0)
SWARMS, RESTARTS = (8, 16, 32, 64), (0.0, 0.001, 0.01, 0.05)


def mutate_dna(d, rng):
    d = dict(d, focus=list(d["focus"]))
    if rng.random() < 0.35:
        d["flips"] = min(8, max(1, d["flips"] + rng.choice((-2, -1, 1, 2))))
    for i in range(16):
        if rng.random() < 0.15:
            d["focus"][i] = rng.randint(0, 3)
    if not any(d["focus"]):
        d["focus"][rng.randrange(16)] = 1
    if rng.random() < 0.25:
        d["swarm"] = rng.choice(SWARMS)
    if rng.random() < 0.2:
        d["ties"] = not d["ties"]
    if rng.random() < 0.25:
        d["restart"] = rng.choice(RESTARTS)
    return d


def poke(msg, dna, rng, M1):
    words = list(msg)
    idx = list(range(16))
    for _ in range(dna["flips"]):
        i = rng.choices(idx, weights=dna["focus"])[0]
        words[i] ^= 1 << rng.randrange(32)
    if words == list(M1):                              # never return M1 itself
        words[rng.choices(idx, weights=dna["focus"])[0]] ^= 1 << rng.randrange(32)
    return words


def swarm_search(dna, R, seed, budget):
    rng = random.Random(seed)
    M1 = [rng.getrandbits(32) for _ in range(16)]
    H1 = compress(M1, R)
    M2 = poke(M1, dna, rng, M1)
    best, evals = dist(compress(M2, R), H1), 1
    while evals + dna["swarm"] <= budget and best > 0:
        if dna["restart"] and rng.random() < dna["restart"]:
            M2 = poke(M1, dna, rng, M1)
            best = dist(compress(M2, R), H1)
            evals += 1
            continue
        scored = []
        for _ in range(dna["swarm"]):
            m = poke(M2, dna, rng, M1)
            scored.append((dist(compress(m, R), H1), m))
        evals += dna["swarm"]
        s, m = min(scored, key=lambda x: x[0])
        if s < best or (dna["ties"] and s == best):
            best, M2 = s, m
    return best


def random_search(R, seed, budget):
    rng = random.Random(seed)
    M1 = [rng.getrandbits(32) for _ in range(16)]
    H1 = compress(M1, R)
    best = 256
    for _ in range(budget):
        best = min(best, dist(compress([rng.getrandbits(32) for _ in range(16)], R), H1))
    return best


def main():
    self_test()
    t0, out = time.time(), {}

    # 1. DNA battle for the searcher itself, at 20 steps, fresh messages every generation.
    brng, champ = random.Random(26), dict(DEFAULT)
    lineage = []
    for gen in range(1, 9):
        pop = [champ] + [mutate_dna(champ, brng) for _ in range(7)]
        seeds = [brng.getrandbits(30) for _ in range(2)]
        scores = [statistics.mean(swarm_search(d, 20, s, 8000) for s in seeds) for d in pop]
        i = min(range(len(pop)), key=lambda j: (scores[j], j))
        champ = pop[i]
        lineage.append(dict(gen=gen, score=scores[i], dna=champ))
        print(f"gen {gen}: best searcher {scores[i]:.1f} bits apart  dna={champ}", flush=True)
    out["battle"] = lineage
    out["champion"] = champ

    # 2. The race, every method on the same messages and budget.
    rows = []
    print("\nsteps | random | default swarm | evolved swarm   (bits still different; 0 = collision)")
    for R in (8, 12, 16, 17, 18, 19, 20, 22, 24, 28, 32, 48, 64):
        seeds = [1000 * R + i for i in range(3)]
        rnd = [random_search(R, s, 20000) for s in seeds]
        dfl = [swarm_search(DEFAULT, R, s, 20000) for s in seeds]
        evo = [swarm_search(champ, R, s, 20000) for s in seeds]
        row = dict(steps=R, trivial=R < 16, random=rnd, default=dfl, evolved=evo)
        rows.append(row)
        print(f"{R:5d} | {min(rnd):6d} | {min(dfl):13d} | {min(evo):13d}"
              f"{'   (trivial: unused message words)' if R < 16 else ''}", flush=True)
    out["race"] = rows
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open("/home/claude/sha_swarm_results.json", "w"), indent=1)
    print(f"\ndone in {out['seconds']}s")


if __name__ == "__main__":
    main()
