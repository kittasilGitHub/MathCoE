import numpy as np
import matplotlib.pyplot as plt

# Linear combination / span: b อยู่ใน span ของคอลัมน์ A หรือไม่?
A = np.array([[1, 0], [0, 1], [1, 1]], float)
for b in (np.array([2, 3, 5.]), np.array([2, 3, 4.])):
    inside = np.linalg.matrix_rank(np.c_[A, b]) == np.linalg.matrix_rank(A)
    print(b, "อยู่ใน span" if inside else "ไม่อยู่ใน span")

# การแปลงเชิงเส้น 2D: หมุน 45°, ยืด, shear
th = np.pi / 4
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
S = np.array([[2, 0], [0, 0.5]]); H = np.array([[1, 1], [0, 1]])
sq = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], float)   # สี่เหลี่ยมหนึ่งหน่วย
fig, ax = plt.subplots(1, 4, figsize=(12, 3))
for a, (name, M) in zip(ax, [("I", np.eye(2)), ("R", R), ("S", S), ("H @ R", H @ R)]):
    p = M @ sq; a.plot(p[0], p[1]); a.set_aspect("equal"); a.set_title(name); a.grid(True)
plt.show()

# ภาพของเวกเตอร์ฐาน = คอลัมน์ของเมทริกซ์
print(R @ np.array([1, 0]), "=", R[:, 0])
# ลำดับสำคัญ: ยืดแล้วหมุน ≠ หมุนแล้วยืด
print(np.allclose(R @ S, S @ R))                               # False

# เปลี่ยนฐาน: พิกัดของ v ใน basis ใหม่
B = np.array([[1, 1], [1, -1]], float); v = np.array([3., 1.])
c = np.linalg.solve(B, v); print("coords =", c, " check:", B @ c)   # [2. 1.]

# Kernel (null space) และ rank-nullity ด้วย SVD
M = np.array([[1, 2, 3], [2, 4, 6]], float)
_, s, Vt = np.linalg.svd(M); null = Vt[np.sum(s > 1e-10):]
print("rank =", np.sum(s > 1e-10), " nullity =", null.shape[0], " M@n ≈ 0:", np.allclose(M @ null.T, 0))
