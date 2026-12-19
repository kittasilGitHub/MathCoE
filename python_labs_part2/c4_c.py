import numpy as np
import matplotlib.pyplot as plt

def area(P):                                   # shoelace formula (บทที่ 2)
    x, y = P
    return 0.5 * abs(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))

sq = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], float)     # สี่เหลี่ยมหนึ่งหน่วย
mats = {"A = [[2,1],[1,3]]": np.array([[2, 1], [1, 3]], float),
        "B = [[1,2],[3,4]]": np.array([[1, 2], [3, 4]], float),
        "C = [[1,2],[2,4]]": np.array([[1, 2], [2, 4]], float)}
fig, ax = plt.subplots(1, 3, figsize=(10, 3.4))
for a, (name, M) in zip(ax, mats.items()):
    img = M @ sq
    print(f"{name}: det = {np.linalg.det(M):6.2f}   area of image = {area(img):.2f}   rank = {np.linalg.matrix_rank(M)}")
    a.plot(*sq, "C0--", label="unit square"); a.fill(*img, "C1", alpha=0.5, label="image")
    a.plot(*img, "C1"); a.set_aspect("equal"); a.grid(True)
    a.set_title(f"{name}\ndet = {np.linalg.det(M):.0f}", fontsize=9); a.legend(fontsize=7)
plt.tight_layout(); plt.show()

# det 3x3 = ปริมาตรของกล่องที่ขึงด้วยสามเวกเตอร์ = a . (b x c)
a_, b_, c_ = np.array([1., 0, 0]), np.array([1., 2, 0]), np.array([0., 1, 3])
M3 = np.array([a_, b_, c_])
print("det 3x3 =", round(np.linalg.det(M3), 6), "  a.(b x c) =", a_ @ np.cross(b_, c_))
R = np.random.default_rng(1).random((4, 4)); S = np.random.default_rng(2).random((4, 4))
print("det(RS) = det R det S:", np.isclose(np.linalg.det(R @ S), np.linalg.det(R) * np.linalg.det(S)))
print("det(R^T) = det R     :", np.isclose(np.linalg.det(R.T), np.linalg.det(R)))
