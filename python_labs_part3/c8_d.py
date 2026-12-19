import numpy as np
import matplotlib.pyplot as plt

# จุดนิ่ง: grad = 0 ; ชนิดของจุดดูจากค่าเฉพาะของ Hessian
def classify(H):
    lam = np.linalg.eigvalsh(H)
    if np.all(lam > 0): return "minimum"
    if np.all(lam < 0): return "maximum"
    if np.any(lam > 0) and np.any(lam < 0): return "saddle"
    return "inconclusive"

# f(x,y) = x^3 - 3x + y^2 : grad = (3x^2 - 3, 2y) -> จุดนิ่ง (1,0) และ (-1,0)
hess = lambda x, y: np.array([[6 * x, 0.0], [0.0, 2.0]])
for pt in [(1, 0), (-1, 0)]:
    H = hess(*pt); print(pt, "eigenvalues", np.linalg.eigvalsh(H), "->", classify(H))

# อานม้า f = x^2 - y^2 ที่ (0,0)
print("saddle x^2-y^2:", classify(np.diag([2.0, -2.0])), "| bowl x^2+y^2:", classify(np.diag([2.0, 2.0])))

# Newton's method เทียบกับ gradient descent บนฟังก์ชัน Rosenbrock-like ที่ condition number สูง
f  = lambda p: (1 - p[0])**2 + 100 * (p[1] - p[0]**2)**2
g  = lambda p: np.array([-2 * (1 - p[0]) - 400 * p[0] * (p[1] - p[0]**2), 200 * (p[1] - p[0]**2)])
Hf = lambda p: np.array([[2 - 400 * p[1] + 1200 * p[0]**2, -400 * p[0]], [-400 * p[0], 200.0]])
p = np.array([-1.2, 1.0]); newton_path = [p.copy()]
for k in range(20):
    p = p - np.linalg.solve(Hf(p), g(p)); newton_path.append(p.copy())
    if np.linalg.norm(g(p)) < 1e-10: break
print("Newton: converged in", len(newton_path) - 1, "steps to", p.round(6), " f =", f"{f(p):.1e}")
p = np.array([-1.2, 1.0]); gd_path = [p.copy()]
for k in range(20000):
    p = p - 0.001 * g(p)
    if k % 200 == 0: gd_path.append(p.copy())
print("Gradient descent (eta=0.001, 20000 steps): p =", p.round(4), " f =", f"{f(p):.2e}")

# ตัวคูณลากรองจ์: min x^2+y^2 s.t. x + y = 1  -> grad f = lambda * grad g
# แก้ระบบเชิงเส้น: 2x - lam = 0, 2y - lam = 0, x + y = 1
K = np.array([[2, 0, -1], [0, 2, -1], [1, 1, 0]], float); rhs = np.array([0, 0, 1.0])
x, y, lam = np.linalg.solve(K, rhs)
print(f"Lagrange: x={x}, y={y}, lambda={lam}  (distance from origin to line = {np.hypot(x, y):.4f} = 1/sqrt(2))")

fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
X, Y = np.meshgrid(np.linspace(-2, 2, 200), np.linspace(-2, 2, 200))
ax[0].contour(X, Y, X**2 - Y**2, 20, cmap="RdBu"); ax[0].plot(0, 0, "k*", ms=10); ax[0].set_title("saddle: lambda = (+2, -2)", fontsize=9); ax[0].set_aspect("equal")
Xr, Yr = np.meshgrid(np.linspace(-1.5, 1.5, 300), np.linspace(-3.5, 2, 300))
ax[1].contour(Xr, Yr, np.log10(f([Xr, Yr]) + 1e-3), 25, cmap="Greys")
npth = np.array(newton_path); gpth = np.array(gd_path)
ax[1].plot(*gpth.T, "b.-", ms=2, lw=.6, label="GD (20000 steps)"); ax[1].plot(*npth.T, "r.-", ms=5, label="Newton"); ax[1].legend(fontsize=8)
ax[1].set_title("Rosenbrock valley", fontsize=9)
t = np.linspace(-0.5, 1.5, 100); ax[2].contour(X + 0.5 - 0.5, Y, X**2 + Y**2, 8, cmap="Greys"); ax[2].plot(t, 1 - t, "b", label="x + y = 1")
ax[2].plot(x, y, "r*", ms=12); ax[2].arrow(x, y, 0.5 * x * 2 / 1.2, 0.5 * y * 2 / 1.2, color="crimson", head_width=0.06); ax[2].set_aspect("equal"); ax[2].set_xlim(-1, 2); ax[2].set_ylim(-1, 2)
ax[2].set_title("constrained minimum: grad f parallel to grad g", fontsize=9); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.show()
