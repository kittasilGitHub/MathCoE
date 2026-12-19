import numpy as np
import time
from scipy.linalg import lu, lu_factor, lu_solve

# LU factorization: PA = LU  (Gaussian elimination ที่เก็บตัวคูณไว้)
A = np.array([[2., 1, 1], [4, 3, 3], [8, 7, 9]])
P, L, U = lu(A)
print("L =\n", L.round(3), "\nU =\n", U.round(3))
print("A = P L U:", np.allclose(A, P @ L @ U), "   det A = prod(diag U) * sign(P):",
      round(np.prod(np.diag(U)) * np.linalg.det(P), 6), "vs", round(np.linalg.det(A), 6))

# แก้ระบบเดียวกันกับ b หลายตัว: แยก LU ครั้งเดียว (n^3) แล้วแก้แต่ละ b ใช้ n^2
rng = np.random.default_rng(0); n = 800
A = rng.normal(size=(n, n)); Bs = rng.normal(size=(n, 50))
t0 = time.perf_counter()
for k in range(50): np.linalg.solve(A, Bs[:, k])
t1 = time.perf_counter()
lu_piv = lu_factor(A)
for k in range(50): lu_solve(lu_piv, Bs[:, k])
t2 = time.perf_counter()
X = lu_solve(lu_piv, Bs)
print("same answers:", np.allclose(A @ X, Bs))
print("factor once is faster than solving from scratch 50 times:", (t2 - t1) < (t1 - t0))

# solve เทียบกับ inv(A) @ b : ความแม่นยำบนเมทริกซ์ที่ cond สูง
H = 1 / (np.arange(1, 11)[:, None] + np.arange(10)); xt = np.ones(10); b = H @ xt
print("Hilbert n=10:  solve error =", f"{np.abs(np.linalg.solve(H, b) - xt).max():.1e}",
      "  inv @ b error =", f"{np.abs(np.linalg.inv(H) @ b - xt).max():.1e}")
