import numpy as np

# ข้อ 1: det และอินเวอร์สของ [[1,2],[3,4]]
M = np.array([[1., 2.], [3., 4.]])
print("ex1: det =", round(np.linalg.det(M), 6), " inv =\n", np.linalg.inv(M).round(3))

# ข้อ 2: การคูณไม่สลับที่
A = np.array([[1, 2], [0, 1]]); B = np.array([[0, 1], [1, 0]])
print("ex2: AB =", (A @ B).tolist(), " BA =", (B @ A).tolist())

# ข้อ 4: จำนวนสามเหลี่ยมในกราฟไม่มีทิศทาง = trace(A^3) / 6
T = np.array([[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 1], [0, 0, 1, 0]])
print("ex4: trace(T^3)/6 =", np.trace(np.linalg.matrix_power(T, 3)) // 6, "triangle(s)")

# ข้อ 5: k ที่น้อยที่สุดให้ error สัมพัทธ์ < 5% (ภาพเดียวกับ Lab 4.5)
n = 128
y, x = np.mgrid[0:n, 0:n] / (n - 1)
img = 0.3 * x + 0.2 * y + 0.5 * ((x - 0.5)**2 + (y - 0.5)**2 < 0.08)
img += 0.15 * (np.sin(2 * np.pi * 8 * x) > 0) * (y > 0.75)
img += 0.01 * np.random.default_rng(0).normal(size=img.shape)
s = np.linalg.svd(img, compute_uv=False)
err = np.sqrt(np.clip(1 - np.cumsum(s**2) / np.sum(s**2), 0, None))         # error สัมพัทธ์ของ rank-k
k5 = int(np.argmax(err < 0.05)) + 1
print("ex5: smallest k with error < 5% =", k5, " storage ratio =",
      round(k5 * (2 * n + 1) / img.size, 3))

# ข้อ 6: det(A^-1) = 1/det(A), det(cA) = c^n det(A)
R = np.random.default_rng(3).random((4, 4))
print("ex6:", np.isclose(np.linalg.det(np.linalg.inv(R)), 1 / np.linalg.det(R)),
      np.isclose(np.linalg.det(2 * R), 2**4 * np.linalg.det(R)))

# ข้อ 7: error ของคำตอบ <= cond * eps (ขอบบน)
for m in (6, 8, 10):
    H = 1 / (np.arange(1, m + 1)[:, None] + np.arange(m))
    xs = np.linalg.solve(H, H @ np.ones(m))
    print(f"ex7: n={m:2d}  actual err = {np.abs(xs - 1).max():.1e}  cond*eps = {np.linalg.cond(H) * 2.2e-16:.1e}")

# ข้อ 8: เมทริกซ์หมุนมี det = 1 และ R^-1 = R^T
th = np.radians(37)
Rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
print("ex8: det =", round(np.linalg.det(Rot), 12), " R^T R = I:", np.allclose(Rot.T @ Rot, np.eye(2)),
      " inv = transpose:", np.allclose(np.linalg.inv(Rot), Rot.T))
