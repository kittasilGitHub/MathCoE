import numpy as np, math

print("1) rel err 22/7:", f"{abs(22/7 - math.pi)/math.pi:.2e}")
n = 0
while 1.0 + 2.0**-n != 1.0: n += 1
print("2) smallest n with 1 + 2^-n == 1:", n, " -> eps = 2^-52 =", 2.0**-52, " (np.finfo eps =", np.finfo(float).eps, ")")
print("3) 355/113 rel err:", f"{abs(355/113 - math.pi)/math.pi:.2e}")

a, b, c = 1.0, -1e8, 1.0; d = math.sqrt(b*b - 4*a*c)
small_naive = (-b - d) / (2*a); q = -0.5 * (b + math.copysign(d, b)); small_stable = c / q
print("4) small root naive:", small_naive, " stable:", small_stable, " product check (stable) =", q / a * small_stable)

def sin_t(x, n): return sum((-1)**k * x**(2*k + 1) / math.factorial(2*k + 1) for k in range(n))
for n in range(1, 12):
    if abs(sin_t(1.0, n) - math.sin(1.0)) < 1e-10: break
print("5) terms of Taylor sin(1) for error < 1e-10:", n, " error =", f"{abs(sin_t(1.0, n) - math.sin(1.0)):.1e}")

x = np.float32(1.0); k = 0
while np.float32(x) + np.float32(1) != x:
    x *= np.float32(2); k += 1
print("6) float32: n + 1 == n first at n =", int(x), "= 2^", k)

rng = np.random.default_rng(5); v = rng.uniform(0, 1, 1_000_000).astype(np.float32)
naive = np.float32(0)
for t in v: naive += t
kahan_s = np.float32(0); comp = np.float32(0)
for t in v:
    y = t - comp; tt = kahan_s + y; comp = (tt - kahan_s) - y; kahan_s = tt
ref = math.fsum(v.astype(np.float64))
print(f"7) float32 sum of 1e6 numbers: fsum = {ref:.4f}, naive err = {abs(float(naive) - ref):.3f}, Kahan err = {abs(float(kahan_s) - ref):.4f}")

f = math.exp; hs = 10.0 ** -np.arange(1, 14, 0.25)
errs = [abs((f(1 + h) - f(1 - h)) / (2*h) - f(1)) for h in hs]
print("8) best h =", f"{hs[int(np.argmin(errs))]:.1e}", " min error =", f"{min(errs):.1e}", " theory eps^(1/3) =", f"{np.finfo(float).eps**(1/3):.1e}")
