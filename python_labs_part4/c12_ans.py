import numpy as np
from numpy.polynomial import Chebyshev, Polynomial
from scipy.optimize import curve_fit

# 1-3) เส้นตรงผ่านข้อมูล (1,2) (2,3) (3,5) (4,4)
x = np.array([1., 2, 3, 4]); y = np.array([2., 3, 5, 4]); A = np.column_stack([np.ones(4), x])
n = 4; b = (n * (x @ y) - x.sum() * y.sum()) / (n * (x @ x) - x.sum()**2); a = (y.sum() - b * x.sum()) / n
r = y - (a + b * x)
print(f"1) sums: Sx={x.sum():.0f} Sy={y.sum():.0f} Sxy={x@y:.0f} Sxx={x@x:.0f}  ->  b = {b:.2f}, a = {a:.2f}   residuals = {r.round(2)}  SSE = {r@r:.2f}")
print(f"2) R^2 = 1 - SSE/SST = 1 - {r@r:.2f}/{np.sum((y-y.mean())**2):.2f} = {1 - r@r/np.sum((y-y.mean())**2):.2f}")
print("3) A^T r =", (A.T @ r).round(12), " (residual is orthogonal to both columns)")

# 4) y = A e^{kt}, noise คูณ : log-linear fit
rng = np.random.default_rng(2); t = np.arange(0, 5.0); yy = 2 * np.exp(0.5 * t) * np.exp(rng.normal(0, 0.05, 5))
k, lnA = np.polyfit(t, np.log(yy), 1); print(f"4) log-linear fit: A = {np.exp(lnA):.3f}, k = {k:.4f}  (true 2, 0.5)")

# 5) เลือก lambda ของ ridge ดีกรี 15 ด้วย 5-fold CV (ข้อมูลชุดเดียวกับ Lab 12.2)
rng = np.random.default_rng(4); f = lambda x: np.sin(2*np.pi*x)
x_tr = np.sort(rng.uniform(0, 1, 20)); y_tr = f(x_tr) + rng.normal(0, 0.25, 20); x_te = np.sort(rng.uniform(0, 1, 200)); y_te = f(x_te) + rng.normal(0, 0.25, 200)
cheb = lambda x, d: np.polynomial.chebyshev.chebvander(2*x - 1, d)
def cv(lam, d=15, k=5):
    idx = np.arange(20); np.random.default_rng(0).shuffle(idx); folds = np.array_split(idx, k); e = []
    for i in range(k):
        te_i = folds[i]; tr_i = np.concatenate([folds[j] for j in range(k) if j != i]); Ai = cheb(x_tr[tr_i], d)
        c = np.linalg.solve(Ai.T @ Ai + lam * np.eye(d + 1), Ai.T @ y_tr[tr_i]); e.append(np.mean((cheb(x_tr[te_i], d) @ c - y_tr[te_i])**2))
    return np.sqrt(np.mean(e))
lams = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]; cvs = [cv(l) for l in lams]; best = lams[int(np.argmin(cvs))]
Ad = cheb(x_tr, 15); c = np.linalg.solve(Ad.T @ Ad + best * np.eye(16), Ad.T @ y_tr)
print("5) CV RMSE by lambda:", {l: round(float(v), 3) for l, v in zip(lams, cvs)}, "-> best lambda", best, " test RMSE =", round(float(np.sqrt(np.mean((cheb(x_te, 15) @ c - y_te)**2))), 3))

# 6) cos x บน [-pi/2, pi/2] ดีกรี 4: Taylor เทียบ Chebyshev interpolation
tt = np.linspace(-np.pi/2, np.pi/2, 20001); tay = Polynomial([1, 0, -1/2, 0, 1/24]); ch = Chebyshev.interpolate(np.cos, 4, domain=[-np.pi/2, np.pi/2])
print(f"6) cos on [-pi/2, pi/2], degree 4: Taylor max err = {np.max(np.abs(tay(tt) - np.cos(tt))):.2e}   Chebyshev = {np.max(np.abs(ch(tt) - np.cos(tt))):.2e}")

# 7) power law y = a x^b + additive noise: Gauss-Newton (curve_fit) เทียบกับ log-linear
rng = np.random.default_rng(6); xs = np.linspace(0.5, 5, 25); ys = 2 * xs**1.5 + rng.normal(0, 0.5, 25)
pn, _ = curve_fit(lambda x, a, b: a * x**b, xs, ys, p0=[1, 1]); m = ys > 0; cl = np.polyfit(np.log(xs[m]), np.log(ys[m]), 1)
print(f"7) curve_fit: a = {pn[0]:.3f}, b = {pn[1]:.3f};  log-linear: a = {np.exp(cl[1]):.3f}, b = {cl[0]:.3f}  (true 2, 1.5)")

# 8) leverage (ผลจาก Lab 12.4)
rng = np.random.default_rng(8); xl = np.linspace(0, 10, 30); yl = 2 + 0.5*xl + rng.normal(0, 0.3, 30); Al = np.column_stack([np.ones(30), xl])
y_a = yl.copy(); y_a[0] += 6; y_b = yl.copy(); y_b[15] += 6
print("8) slope with +6 error at x=0:", round(float(np.linalg.lstsq(Al, y_a, rcond=None)[0][1]), 3), " at x~5:", round(float(np.linalg.lstsq(Al, y_b, rcond=None)[0][1]), 3), " (true 0.5)")
