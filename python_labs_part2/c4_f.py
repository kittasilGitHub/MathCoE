import numpy as np
import matplotlib.pyplot as plt

# (1) det เล็กไม่ได้แปลว่าเมทริกซ์ใกล้เป็น singular
A = 0.1 * np.eye(20)
print("det(0.1 I) =", np.linalg.det(A), " rank =", np.linalg.matrix_rank(A),
      " cond =", np.linalg.cond(A))

# (2) cond สูงแปลว่าเมทริกซ์ "เกือบ" singular แม้ det จะไม่เล็กจนน่าสงสัย
for n in (4, 8, 12):
    H = 1 / (np.arange(1, n + 1)[:, None] + np.arange(n))      # Hilbert matrix
    xt = np.ones(n); b = H @ xt
    x = np.linalg.solve(H, b)
    print(f"Hilbert n={n:2d}: cond = {np.linalg.cond(H):9.2e}  det = {np.linalg.det(H):9.2e}"
          f"  max |x - 1| = {np.abs(x - xt).max():.1e}")

# (3) อินเวอร์ส 2x2 ด้วยสูตร และ (AB)^-1 = B^-1 A^-1
A = np.array([[2., 1.], [1., 3.]]); B = np.array([[1., 2.], [0., 1.]])
Ai = np.linalg.inv(A)
print("A^-1 =\n", Ai.round(4), "\n formula (1/det)[[d,-b],[-c,a]] =\n",
      (np.array([[3, -1], [-1, 2]]) / 5).round(4))
print("(AB)^-1 == B^-1 A^-1:", np.allclose(np.linalg.inv(A @ B), np.linalg.inv(B) @ Ai))

fig, ax = plt.subplots(figsize=(5, 3.3))
ns = np.arange(2, 13)
ax.semilogy(ns, [np.linalg.cond(1 / (np.arange(1, n + 1)[:, None] + np.arange(n))) for n in ns], "o-")
ax.axhline(1 / np.finfo(float).eps, color="r", ls="--", label="1/eps (all digits lost)")
ax.set_xlabel("n"); ax.set_ylabel("cond(Hilbert n x n)"); ax.legend(); ax.grid(True)
plt.tight_layout(); plt.show()
