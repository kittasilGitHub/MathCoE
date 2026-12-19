import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial import chebyshev as C

rng = np.random.default_rng(1)
x = np.linspace(0, 10, 30); y = 2.5 * x + 4 + rng.normal(0, 2, x.size)

# Least squares ด้วย normal equations: (A^T A) w = A^T y
A = np.c_[x, np.ones_like(x)]
w = np.linalg.solve(A.T @ A, A.T @ y); print("normal eq:", w.round(3))
print("polyfit  :", np.polyfit(x, y, 1).round(3))
print("lstsq    :", np.linalg.lstsq(A, y, rcond=None)[0].round(3))
res = y - A @ w; print("A^T r ≈ 0:", np.allclose(A.T @ res, 0, atol=1e-8))
print("R^2 =", (1 - res @ res / ((y - y.mean()) @ (y - y.mean()))).round(4))

# Overfitting: train/test error vs degree
xt = np.sort(rng.uniform(0, 10, 15)); yt = 2.5*xt + 4 + rng.normal(0, 2, 15)
xv = np.sort(rng.uniform(0, 10, 200)); yv = 2.5*xv + 4 + rng.normal(0, 2, 200)
for d in (1, 3, 8, 12):
    c = np.polyfit(xt, yt, d)
    print(d, "train:", np.mean((np.polyval(c, xt) - yt)**2).round(2), " test:", np.mean((np.polyval(c, xv) - yv)**2).round(2))

# Nonlinear curve fit: y = a e^{-bt}  -> ใช้ log ทำให้เป็นเชิงเส้น
t = np.linspace(0, 5, 20); yy = 3 * np.exp(-0.7 * t) * (1 + rng.normal(0, 0.02, t.size))
slope, inter = np.polyfit(t, np.log(yy), 1); print("a =", np.exp(inter).round(3), " b =", (-slope).round(3))

# Function approximation: sin x บน [-pi, pi] ด้วย Taylor vs Chebyshev (ดีกรี 5)
xs = np.linspace(-np.pi, np.pi, 1000)
taylor = xs - xs**3/6 + xs**5/120
cheb = C.Chebyshev.interpolate(np.sin, 5, domain=[-np.pi, np.pi])(xs)
print("max err Taylor   :", np.abs(taylor - np.sin(xs)).max().round(4))
print("max err Chebyshev:", np.abs(cheb - np.sin(xs)).max().round(4))
