import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BarycentricInterpolator

f = lambda x: 1 / (1 + 25 * x**2)                    # ฟังก์ชัน Runge บน [-1, 1]
t = np.linspace(-1, 1, 4001)
def nodes(n, kind):
    k = np.arange(n + 1)
    return np.linspace(-1, 1, n + 1) if kind == "equi" else np.cos((2 * k + 1) * np.pi / (2 * n + 2))
def max_err(n, kind): return np.max(np.abs(BarycentricInterpolator(nodes(n, kind), f(nodes(n, kind)))(t) - f(t)))
print("  n   equispaced    Chebyshev")
ns = [4, 8, 12, 16, 20, 30, 40]; E_eq, E_ch = [], []
for n in ns:
    E_eq.append(max_err(n, "equi")); E_ch.append(max_err(n, "cheb")); print(f"{n:3d}   {E_eq[-1]:10.3e}   {E_ch[-1]:10.3e}")

# Lebesgue constant: ขยายความผิดพลาดของข้อมูลในการ interpolate  (max sum |L_i(x)|)
def lebesgue(xs):
    tt = np.linspace(-1, 1, 3001); S = np.zeros_like(tt)
    for i in range(len(xs)):
        Li = np.ones_like(tt)
        for j in range(len(xs)):
            if j != i: Li *= (tt - xs[j]) / (xs[i] - xs[j])
        S += np.abs(Li)
    return S.max()
print("Lebesgue constant  n=10:", f"equi {lebesgue(nodes(10, 'equi')):.1f}, Chebyshev {lebesgue(nodes(10, 'cheb')):.2f}", "  n=20:", f"equi {lebesgue(nodes(20, 'equi')):.0f}, Chebyshev {lebesgue(nodes(20, 'cheb')):.2f}")

# ผลของ noise: ใส่ noise 1e-3 ในข้อมูลที่ n = 20
rng = np.random.default_rng(0); n = 20; noise = rng.normal(0, 1e-3, n + 1)
for kind in ("equi", "cheb"):
    xs = nodes(n, kind); P = BarycentricInterpolator(xs, f(xs) + noise); print(f"n=20 {kind:5s}: max error with 1e-3 noise in data = {np.max(np.abs(P(t) - f(t))):.3f}")

# ตำแหน่งที่ error สูงสุดของ equispaced n = 12
xs = nodes(12, "equi"); err = np.abs(BarycentricInterpolator(xs, f(xs))(t) - f(t)); print("n=12 equispaced worst error at x =", round(float(t[np.argmax(err)]), 3), "(near the end of the interval)")
print("Chebyshev nodes cluster at the ends: spacing near 0 =", round(float(np.diff(np.sort(nodes(12, 'cheb')))[6]), 3), " near the end =", round(float(np.diff(np.sort(nodes(12, 'cheb')))[0]), 3))

fig, ax = plt.subplots(1, 3, figsize=(12, 3.7))
for a, kind, ttl in [(ax[0], "equi", "equispaced, n = 12"), (ax[1], "cheb", "Chebyshev nodes, n = 12")]:
    xs = nodes(12, kind); a.plot(t, f(t), "k", label="f(x)"); a.plot(t, BarycentricInterpolator(xs, f(xs))(t), "r", label="interpolant"); a.plot(xs, f(xs), "bo", ms=4)
    a.set_ylim(-0.6, 1.3); a.legend(fontsize=8); a.set_title(ttl, fontsize=9); a.grid(alpha=.3)
ax[2].semilogy(ns, E_eq, "o-", label="equispaced"); ax[2].semilogy(ns, E_ch, "s-", label="Chebyshev"); ax[2].set_xlabel("degree n"); ax[2].set_ylabel("max error"); ax[2].legend(fontsize=8); ax[2].grid(True, which="both", alpha=.3); ax[2].set_title("equispaced diverges, Chebyshev converges", fontsize=9)
plt.tight_layout(); plt.show()
