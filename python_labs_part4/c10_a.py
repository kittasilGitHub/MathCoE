import numpy as np, time
import scipy.linalg as sla
import matplotlib.pyplot as plt

def lu_pp(A):
    """LU แบบ partial pivoting เขียนเอง: คืน P, L, U และจำนวนการคูณ/หาร"""
    A = A.astype(float).copy(); n = len(A); perm = np.arange(n); ops = 0
    for k in range(n - 1):
        p = k + np.argmax(np.abs(A[k:, k]))
        if p != k: A[[k, p]] = A[[p, k]]; perm[[k, p]] = perm[[p, k]]
        for i in range(k + 1, n):
            A[i, k] /= A[k, k]; ops += 1
            for j in range(k + 1, n):
                A[i, j] -= A[i, k] * A[k, j]; ops += 1
    L = np.tril(A, -1) + np.eye(n); U = np.triu(A)
    return perm, L, U, ops

rng = np.random.default_rng(0)
A = rng.normal(size=(6, 6)); perm, L, U, _ = lu_pp(A)
print("max |A[perm] - LU| =", f"{np.abs(A[perm] - L @ U).max():.1e}", "  max |L| =", np.abs(L).max().round(3), "(<= 1 with pivoting)")
b = rng.normal(size=6)
y = sla.solve_triangular(L, b[perm], lower=True); x = sla.solve_triangular(U, y)
print("forward+back substitution error vs np.linalg.solve:", f"{np.abs(x - np.linalg.solve(A, b)).max():.1e}")

print("n    mult/div count   n^3/3")
for n in (10, 20, 40, 80):
    _, _, _, ops = lu_pp(rng.normal(size=(n, n))); print(f"{n:3d}  {ops:12d}   {n**3/3:10.0f}   ratio {ops/(n**3/3):.2f}")

# เวลา: ขยาย n เป็น 2 เท่า -> เวลาควรเป็น ~8 เท่า (O(n^3))
ns = [200, 400, 800, 1600]; ts = []
for n in ns:
    M = rng.normal(size=(n, n)); v = rng.normal(size=n); best = 1e9
    for _ in range(3):
        t0 = time.perf_counter(); np.linalg.solve(M, v); best = min(best, time.perf_counter() - t0)
    ts.append(best)
slope = np.polyfit(np.log(ns), np.log(ts), 1)[0]
print("fitted exponent of time vs n:", round(slope, 1), "  within 2..3.5:", 2 <= slope <= 3.5)

# แก้หลายด้านขวาของสมการ: แยก LU ครั้งเดียว ใช้ซ้ำ
n = 800; M = rng.normal(size=(n, n)); B = rng.normal(size=(n, 50))
lu, piv = sla.lu_factor(M); X = sla.lu_solve((lu, piv), B)
print("50 right-hand sides with one LU: max residual =", f"{np.abs(M @ X - B).max():.1e}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
nn = np.array([10, 20, 40, 80]); cnt = [lu_pp(rng.normal(size=(k, k)))[3] for k in nn]
ax[0].loglog(nn, cnt, "o-", label="counted operations"); ax[0].loglog(nn, nn**3 / 3, "k--", label="n^3 / 3"); ax[0].set_xlabel("n"); ax[0].legend(); ax[0].set_title("operation count of LU", fontsize=9); ax[0].grid(True, which="both", alpha=.3)
ax[1].loglog(ns, ts, "s-", label="np.linalg.solve (measured)"); ax[1].loglog(ns, ts[0] * (np.array(ns) / ns[0])**3, "k--", label="slope 3"); ax[1].set_xlabel("n"); ax[1].set_ylabel("seconds"); ax[1].legend(fontsize=8); ax[1].set_title("running time grows about n^3", fontsize=9); ax[1].grid(True, which="both", alpha=.3)
plt.tight_layout(); plt.show()
