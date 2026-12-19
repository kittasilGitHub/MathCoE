import numpy as np
import matplotlib.pyplot as plt

# เครือข่าย 6 โหนด: A[i, j] = 1 ถ้ามีลิงก์ i -> j
names = list("ABCDEF")
edges = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (1, 3), (5, 0)]
A = np.zeros((6, 6), int)
for i, j in edges: A[i, j] = 1
A2 = A @ A; A3 = A2 @ A
print("A^2[A->D] =", A2[0, 3], " (A->B->D, A->C->D)")
A4 = A3 @ A; A5 = A4 @ A
print("walks A->F of length 3, 4, 5 =", A3[0, 5], A4[0, 5], A5[0, 5])
print("trace(A^3), trace(A^5) =", np.trace(A3), np.trace(A5), "(เส้นทางที่วนกลับจุดเริ่มต้น)")

# ถึงกันได้ภายใน k ก้าวหรือไม่: รวมกำลังของ A
reach = np.zeros((6, 6), int); Ak = np.eye(6, dtype=int)
for k in range(1, 6):
    Ak = Ak @ A; reach |= (Ak > 0)
print("reachable pairs within 5 steps:", int(reach.sum()), "of 36")
print("A can reach F in:", [k for k in range(1, 7) if np.linalg.matrix_power(A, k)[0, 5] > 0])

pos = np.array([[0, 1], [1, 2], [1, 0], [2, 1], [3, 2], [3, 0]], float)
fig, ax = plt.subplots(1, 4, figsize=(12, 3))
for i, j in edges:
    ax[0].annotate("", xy=pos[j], xytext=pos[i], arrowprops=dict(arrowstyle="->", shrinkA=10, shrinkB=10))
for k, nm in enumerate(names): ax[0].text(*pos[k], nm, ha="center", va="center", fontsize=12,
        bbox=dict(boxstyle="circle", fc="lightyellow"))
ax[0].set_xlim(-0.5, 3.5); ax[0].set_ylim(-0.5, 2.5); ax[0].axis("off"); ax[0].set_title("network")
for a, M, t in zip(ax[1:], (A, A2, A3), ("A", "A²", "A³")):
    im = a.imshow(M, cmap="Blues"); a.set_title(t)
    a.set_xticks(range(6)); a.set_xticklabels(names); a.set_yticks(range(6)); a.set_yticklabels(names)
    for (i, j), v in np.ndenumerate(M): a.text(j, i, v, ha="center", va="center", fontsize=8)
plt.tight_layout(); plt.show()
