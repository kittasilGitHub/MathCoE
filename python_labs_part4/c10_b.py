import numpy as np
import matplotlib.pyplot as plt

# 1) residual เล็ก แต่ error ใหญ่ เมื่อเมทริกซ์ใกล้ singular
A = np.array([[1.0, 1.0], [1.0, 1.0001]]); x_true = np.array([1.0, 1.0]); b = A @ x_true
x_bad = np.array([2.0, 0.0])
print("cond(A) =", f"{np.linalg.cond(A):.2e}")
print("candidate x =", x_bad, " residual |b - A x| =", f"{np.linalg.norm(b - A @ x_bad):.1e}", " error |x - x_true| =", np.linalg.norm(x_bad - x_true))
print("bound: rel error <= cond * rel residual =", f"{np.linalg.cond(A) * np.linalg.norm(b - A @ x_bad) / np.linalg.norm(b):.2f}", " actual rel error =", round(np.linalg.norm(x_bad - x_true) / np.linalg.norm(x_true), 3))

# 2) สร้างเมทริกซ์ที่ condition number กำหนดได้ด้วย SVD แล้ววัด error จริงเทียบ kappa * eps
rng = np.random.default_rng(1); n = 50; eps = np.finfo(float).eps
def make(kappa):
    U, _ = np.linalg.qr(rng.normal(size=(n, n))); V, _ = np.linalg.qr(rng.normal(size=(n, n)))
    s = np.logspace(0, -np.log10(kappa), n); return U @ np.diag(s) @ V.T
print("kappa     rel error     residual     kappa*eps")
kap, errs, ress = [], [], []
for k in (1e0, 1e2, 1e4, 1e6, 1e8, 1e10, 1e12, 1e14):
    M = make(k); xt = rng.normal(size=n); bb = M @ xt; xs = np.linalg.solve(M, bb)
    e = np.linalg.norm(xs - xt) / np.linalg.norm(xt); r = np.linalg.norm(bb - M @ xs) / np.linalg.norm(bb)
    kap.append(k); errs.append(e); ress.append(r)
    print(f"{k:7.0e}   {e:.2e}   {r:.2e}   {k*eps:.2e}")

# 3) iterative refinement:  x <- x + solve(A, b - A x)
#    วัด error เทียบกับคำตอบของระบบที่เก็บไว้จริง (อ้างอิงจาก residual ความแม่นยำสูง)
M = make(1e7); xt = rng.normal(size=n); bb = M @ xt
Ml = M.astype(np.longdouble); bl = bb.astype(np.longdouble)
def residual_ld(x): return (bl - Ml @ x.astype(np.longdouble)).astype(float)
xref = np.linalg.solve(M, bb)
for _ in range(10): xref = xref + np.linalg.solve(M, residual_ld(xref))
err = lambda x: np.linalg.norm(x - xref) / np.linalg.norm(xref)
xs = np.linalg.solve(M, bb); print("plain solve, kappa=1e7: error vs exact solution of stored system =", f"{err(xs):.1e}")
print("refine, residual in float64   :", end=" ")
for it in range(4):
    print(f"{err(xs):.1e}", end="  "); xs = xs + np.linalg.solve(M, bb - M @ xs)
print()
xs = np.linalg.solve(M, bb); print("refine, residual in long double:", end=" ")
for it in range(4):
    print(f"{err(xs):.1e}", end="  "); xs = xs + np.linalg.solve(M, residual_ld(xs))
print()

fig, ax = plt.subplots(1, 1, figsize=(9, 4))
ax.loglog(kap, errs, "o-", label="relative error of x"); ax.loglog(kap, ress, "s-", label="relative residual")
ax.loglog(kap, np.array(kap) * eps, "k--", label="kappa * eps")
ax.set_xlabel("condition number kappa"); ax.set_ylabel("relative size"); ax.legend(fontsize=8); ax.grid(True, which="both", alpha=.3)
ax.set_title("residual stays at eps, error grows like kappa * eps", fontsize=9)
plt.tight_layout(); plt.show()
