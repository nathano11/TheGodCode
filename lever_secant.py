"""The lever (a 2-adic secant step): does each new estimate inherit the digits of BOTH
previous ones, so that digit counts follow Fibonacci and grow by the golden ratio?
f(s) = P(5^s - 1), P with a root theta = 5^{s*} - 1 for a random 2-adic s*."""
import random
N = 6000
MOD = 1 << N
PHI = (1 + 5 ** 0.5) / 2
def v2(x):
    x %= MOD
    return N if x == 0 else (x & -x).bit_length() - 1
def five_pow(s):
    return pow(5, s % (1 << (N - 2)), MOD)
rng = random.Random(26)
for trial in range(4):
    s_star = rng.getrandbits(N)
    theta = (five_pow(s_star) - 1) % MOD
    theta2 = 4 * rng.getrandbits(64) + 2          # the other root, = 2 mod 4
    def f(s):
        x = five_pow(s) - 1
        return ((x - theta) * (x - theta2)) % MOD
    a = s_star + 4 + 8 * rng.getrandbits(30)       # 2 correct digits
    b = s_star + 8 + 16 * rng.getrandbits(30)      # 3 correct digits
    fa, fb = f(a), f(b)
    errs, prec = [v2(a - s_star), v2(b - s_star)], N
    while True:
        den, num = (fb - fa) % MOD, (a * fb - b * fa) % MOD
        w = v2(den)
        assert v2(num) >= w
        prec -= w
        if prec < 300:
            break
        c = ((num >> w) * pow(den >> w, -1, 1 << prec)) % (1 << prec)
        e = v2(c - s_star)
        if e >= prec - 50:
            break
        errs.append(e)
        a, b, fa, fb = b, c, fb, f(c)
    excess = [errs[i + 1] - errs[i] - errs[i - 1] for i in range(1, len(errs) - 1)]
    ratios = [round(errs[i + 1] / errs[i], 3) for i in range(3, len(errs) - 1)]
    print(f"trial {trial}: correct 2-adic digits after each lever step: {errs}", flush=True)
    print(f"   child - (parent1 + parent2): {excess}", flush=True)
    print(f"   growth ratio per step: {ratios}  -> golden ratio {PHI:.3f}", flush=True)
