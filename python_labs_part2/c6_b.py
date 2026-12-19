import numpy as np
import matplotlib.pyplot as plt

th = np.radians(45)
T = {"I": np.eye(2),
     "rotate 45°": np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]),
     "scale (2, 1.5)": np.diag([2, 1.5]),
     "shear": np.array([[1, 1], [0, 1.]]),
     "reflect (y-axis)": np.array([[-1, 0], [0, 1.]]),
     "project to x-axis": np.array([[1, 0], [0, 0.]])}
R, S = T["rotate 45°"], T["scale (2, 1.5)"]
T["S @ R (rotate, then scale)"] = S @ R
T["R @ S (scale, then rotate)"] = R @ S

# ตัวอักษร F: รูปที่ไม่สมมาตร ทำให้เห็นการสะท้อนและการหมุน
F = np.array([[0, 0], [0, 3], [2, 3], [2, 2.5], [0.6, 2.5], [0.6, 1.8], [1.5, 1.8],
              [1.5, 1.3], [0.6, 1.3], [0.6, 0], [0, 0]], float).T
fig, ax = plt.subplots(2, 4, figsize=(11, 5.4))
for a, (name, M) in zip(ax.ravel(), T.items()):
    P = M @ F
    a.fill(*F, color="lightgray"); a.fill(*P, color="C1", alpha=0.6); a.plot(*P, "C1")
    a.set_aspect("equal"); a.grid(True, lw=0.4); a.set_xlim(-4, 5); a.set_ylim(-3.5, 4.5)
    a.set_title(name, fontsize=8)
    print(f"{name:28s} det = {np.linalg.det(M):5.2f}  rank = {np.linalg.matrix_rank(M)}")
plt.tight_layout(); plt.show()

print("R @ e1 =", (R @ np.array([1, 0])).round(4), " first column of R =", R[:, 0].round(4))
print("S @ R == R @ S ?", np.allclose(S @ R, R @ S))
print("composition = one matrix: (S@R) @ p == S @ (R @ p) :", np.allclose((S @ R) @ F, S @ (R @ F)))
