import numpy as np

# rank-nullity: rank + nullity = จำนวนคอลัมน์ n
M = np.array([[1, 2, 3], [2, 4, 6]], float)
_, s, Vt = np.linalg.svd(M)
rank = int(np.sum(s > 1e-10)); null = Vt[rank:]            # แถวของ Vt ที่เหลือคือฐานของ null space
print("rank =", rank, " nullity =", null.shape[0], " rank + nullity =", rank + null.shape[0], "= n =", M.shape[1])
print("M @ null^T ~ 0:", np.allclose(M @ null.T, 0))

# คำตอบทั่วไปของ Ax = b = คำตอบเฉพาะ + สิ่งใดก็ได้ใน null space
A = np.array([[1, 1, 1, 1], [1, 2, 3, 4], [2, 3, 4, 5]], float); b = np.array([10., 30., 40.])
print("rank A =", np.linalg.matrix_rank(A), " rank [A|b] =", np.linalg.matrix_rank(np.c_[A, b]))
xp = np.linalg.lstsq(A, b, rcond=None)[0]                  # คำตอบเฉพาะ (norm เล็กสุด)
_, s, Vt = np.linalg.svd(A); N = Vt[np.sum(s > 1e-10):].T  # คอลัมน์ของ N เป็นฐานของ null space
print("particular solution:", xp.round(4), " nullity =", N.shape[1])
rng = np.random.default_rng(0)
for _ in range(3):
    x = xp + N @ rng.normal(size=N.shape[1])
    print("another solution:", x.round(3), " A x - b max =", np.abs(A @ x - b).max().round(12))

# image และ kernel ของเมทริกซ์โปรเจกชัน P = u u^T บนทิศ u
u = np.array([1., 2.]) / np.sqrt(5); P = np.outer(u, u)
print("projection matrix P = u u^T:  P@P == P:", np.allclose(P @ P, P), " rank =", np.linalg.matrix_rank(P))
print("kernel direction (perpendicular to u):", np.array([2., -1.]) / np.sqrt(5), "->", (P @ np.array([2., -1.])).round(12))
