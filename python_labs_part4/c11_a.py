import numpy as np
import matplotlib.pyplot as plt

# จุดข้อมูล (0,1) (1,3) (2,2) (4,5)  -> พหุนามดีกรี 3 ที่ผ่านทุกจุด
xs = np.array([0., 1, 2, 4]); ys = np.array([1., 3, 2, 5])

def lagrange(xs, ys, x):
    """P(x) = sum y_i L_i(x),  L_i(x) = prod_{j != i} (x - x_j)/(x_i - x_j)"""
    P = np.zeros_like(x, dtype=float)
    for i in range(len(xs)):
        Li = np.ones_like(x, dtype=float)
        for j in range(len(xs)):
            if j != i: Li *= (x - xs[j]) / (xs[i] - xs[j])
        P += ys[i] * Li
    return P

def divided_differences(xs, ys):
    c = ys.astype(float).copy(); n = len(xs)
    for k in range(1, n): c[k:] = (c[k:] - c[k-1:-1]) / (xs[k:] - xs[:n-k])
    return c
def newton_eval(xs, c, x):
    P = np.full_like(x, c[-1], dtype=float)
    for k in range(len(c) - 2, -1, -1): P = P * (x - xs[k]) + c[k]
    return P

x = np.array([0., 1, 2, 4, 3.0, 0.5])
print("Lagrange at data and x=3, 0.5:", lagrange(xs, ys, x).round(6))
c = divided_differences(xs, ys); print("Newton coefficients (divided differences):", c.round(6))
print("Newton values                :", newton_eval(xs, c, x).round(6))
V = np.vander(xs, increasing=True); coef = np.linalg.solve(V, ys); print("Vandermonde coefficients     :", coef.round(6), "(c0 + c1 x + c2 x^2 + c3 x^3)")
print("polynomial from Vandermonde at x=3:", round(float(np.polyval(coef[::-1], 3.0)), 6))
print("uniqueness: Lagrange/Newton/Vandermonde agree:", np.allclose(lagrange(xs, ys, x), newton_eval(xs, c, x)) and np.allclose(newton_eval(xs, c, x), np.polyval(coef[::-1], x)))

# linear interpolation ด้วยมือ: ระหว่าง (1,3) กับ (2,2) ที่ x = 1.25  ->  3 + 0.25 (2 - 3) = 2.75
print("linear interp at 1.25:", np.interp(1.25, xs, ys), "  cubic polynomial at 1.25:", round(float(lagrange(xs, ys, np.array([1.25]))[0]), 4))

# เพิ่มจุดข้อมูลหนึ่งจุด: Newton ใช้ผลเดิมต่อได้ แต่ Vandermonde ต้องแก้ใหม่ทั้งหมด
xs5 = np.append(xs, 5.0); ys5 = np.append(ys, 4.0); c5 = divided_differences(xs5, ys5)
print("Newton coefficients after adding (5, 4):", c5.round(6), "  first four unchanged:", np.allclose(c5[:4], c))
print("cond(Vandermonde) for 4, 10, 20 equispaced nodes in [0,1]:", [f"{np.linalg.cond(np.vander(np.linspace(0, 1, n), increasing=True)):.1e}" for n in (4, 10, 20)])

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
t = np.linspace(-0.3, 4.3, 300)
for i in range(4):
    yi = np.zeros(4); yi[i] = 1; ax[0].plot(t, lagrange(xs, yi, t), label=f"L{i}")
ax[0].plot(xs, np.zeros(4), "k|", ms=10); ax[0].set_ylim(-1.5, 2.5); ax[0].legend(fontsize=8, ncol=4); ax[0].set_title("Lagrange basis: L_i = 1 at x_i and 0 at other nodes", fontsize=9); ax[0].grid(alpha=.3)
ax[1].plot(t, lagrange(xs, ys, t), label="cubic interpolant"); ax[1].plot(xs, ys, "ro"); ax[1].plot(t, np.interp(t, xs, ys), "--", label="piecewise linear"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3); ax[1].set_title("same data, two interpolants", fontsize=9)
plt.tight_layout(); plt.show()
