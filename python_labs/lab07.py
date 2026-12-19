import numpy as np
import matplotlib.pyplot as plt

A = np.array([[2, 1], [1, 2]], float)
w, V = np.linalg.eigh(A); print("eigenvalues:", w)        # [1. 3.]  (eigh สำหรับเมทริกซ์สมมาตร)
for i in range(2): print(np.allclose(A @ V[:, i], w[i] * V[:, i]))   # True True
print("trace =", np.trace(A), "= sum eig", w.sum(), "| det =", np.linalg.det(A).round(6), "= prod eig", w.prod().round(6))

# Markov chain: สภาพอากาศ (แดด, ฝน)
P = np.array([[0.9, 0.1], [0.5, 0.5]])                    # แถว = วันนี้
w, V = np.linalg.eig(P.T); pi = np.real(V[:, np.argmax(np.real(w))]); pi /= pi.sum()
print("stationary =", pi.round(4), " check:", np.allclose(pi @ P, pi))   # [0.8333 0.1667]

# Power iteration: PageRank 4 หน้าเว็บ
L = np.array([[0, 0, 1, 0.5], [1/3, 0, 0, 0], [1/3, 0.5, 0, 0.5], [1/3, 0.5, 0, 0]])
d = 0.85; M = d * L + (1 - d) / 4 * np.ones((4, 4)); r = np.ones(4) / 4
for _ in range(100): r = M @ r
print("PageRank =", r.round(4), " sum =", r.sum().round(4))

# PCA 2D
rng = np.random.default_rng(0)
X = rng.normal(size=(300, 2)) @ np.array([[3, 1], [0, 0.5]])
Xc = X - X.mean(0); C = Xc.T @ Xc / (len(Xc) - 1)
w, V = np.linalg.eigh(C); print("variance along PCs:", w[::-1].round(3))
plt.scatter(*Xc.T, s=5)
for i in (0, 1): plt.arrow(0, 0, *(V[:, i] * np.sqrt(w[i]) * 2), color="r", width=0.05)
plt.axis("equal"); plt.show()

# เสถียรภาพ: x[k+1] = A x[k] เสถียรเมื่อ |eigenvalue| < 1
for A in (np.array([[0.5, 0.2], [0, 0.8]]), np.array([[1.1, 0], [0, 0.5]])):
    print(max(abs(np.linalg.eigvals(A))) < 1)
