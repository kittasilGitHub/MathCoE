import numpy as np
import matplotlib.pyplot as plt

# (1) b อยู่ใน span ของคอลัมน์ A หรือไม่ : rank ไม่เพิ่มเมื่อต่อ b เข้าไป
A = np.array([[1, 0], [0, 1], [1, 1]], float)
for b in (np.array([2., 3, 5]), np.array([2., 3, 4])):
    inside = np.linalg.matrix_rank(np.c_[A, b]) == np.linalg.matrix_rank(A)
    print(b, "in span" if inside else "NOT in span")

# (2) อิสระเชิงเส้น: ใส่เวกเตอร์เป็นคอลัมน์ แล้วดู rank เทียบกับจำนวนเวกเตอร์
for vecs in ([(1, 2), (2, 4)], [(1, 2), (2, 3)], [(1, 0), (0, 1), (1, 1)]):
    M = np.array(vecs, float).T
    print(vecs, "-> rank", np.linalg.matrix_rank(M), "of", M.shape[1], "vectors:",
          "independent" if np.linalg.matrix_rank(M) == M.shape[1] else "dependent")

# (3) พิกัดในฐานใหม่: v = B c  =>  c = B^-1 v  (แก้ระบบ ไม่ต้องหา inverse)
B = np.array([[1, 1], [1, -1]], float)           # ฐาน {(1,1), (1,-1)} เป็นคอลัมน์
v = np.array([3., 1.])
c = np.linalg.solve(B, v)
print("coordinates of v in basis B:", c, " check B c =", B @ c)
B2 = np.array([[1, 2], [2, 3]], float); v2 = np.array([5., 1.])
print("coordinates of (5,1) in {(1,2),(2,3)}:", np.linalg.solve(B2, v2))

# กริดพิกัดมาตรฐานและกริดของฐานใหม่
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, M, t in zip(ax, (np.eye(2), B), ("standard basis", "basis (1,1), (1,-1)")):
    for k in range(-3, 4):
        for d in range(2):
            p0 = M @ (np.array([k, -3]) if d == 0 else np.array([-3, k]))
            p1 = M @ (np.array([k, 3]) if d == 0 else np.array([3, k]))
            a.plot([p0[0], p1[0]], [p0[1], p1[1]], color="lightgray", lw=0.8)
    for col, cc in zip(M.T, ("C0", "C1")):
        a.annotate("", xy=col, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=cc, lw=2.5))
    a.plot(*v, "ro"); a.text(v[0] + 0.1, v[1] + 0.1, "v = (3, 1)", color="r")
    a.set_xlim(-2, 5); a.set_ylim(-3, 4); a.set_aspect("equal"); a.set_title(t)
ax[0].text(2.4, -2.5, "coords (3, 1)", fontsize=8); ax[1].text(2.4, -2.5, "coords (2, 1)", fontsize=8)
plt.tight_layout(); plt.show()
