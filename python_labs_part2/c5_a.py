import numpy as np
import matplotlib.pyplot as plt

# ระบบ 2 สมการ 2 ตัวแปร = เส้นตรง 2 เส้น: ตัดกัน / ขนาน / ทับกัน
cases = {"unique": (np.array([[1., 1], [2, -1]]), np.array([3., 0])),
         "none": (np.array([[1., 2], [2, 4]]), np.array([3., 7])),
         "infinite": (np.array([[1., 2], [2, 4]]), np.array([3., 6]))}
for name, (A, b) in cases.items():
    rA = np.linalg.matrix_rank(A); rAb = np.linalg.matrix_rank(np.c_[A, b])
    print(f"{name:8s} rank A = {rA}  rank [A|b] = {rAb}  det A = {np.linalg.det(A):5.1f}")
A, b = cases["unique"]; print("unique solution:", np.linalg.solve(A, b))

x = np.linspace(-1, 4, 50)
fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
for a, (name, (A, b)) in zip(ax, cases.items()):
    for row, rhs, c in zip(A, b, ("C0", "C1")):
        a.plot(x, (rhs - row[0] * x) / row[1] if row[1] else np.full_like(x, np.nan), c, lw=2 if c == "C0" else 1.5,
               ls="-" if c == "C0" else "--")
    a.set_xlim(-1, 4); a.set_ylim(-1, 4); a.set_aspect("equal"); a.grid(True); a.set_title(name)
ax[0].plot(1, 2, "ko")
plt.tight_layout(); plt.show()
