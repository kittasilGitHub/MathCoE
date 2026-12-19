import numpy as np

def eig(M):                                   # np.linalg.eig แต่ตัดส่วนจินตภาพทิ้งเมื่อค่าเฉพาะเป็นจำนวนจริง
    w, V = np.linalg.eig(M)
    return (w.real, V.real) if np.all(np.abs(w.imag) < 1e-12) else (w, V)
import matplotlib.pyplot as plt

# 4 หน้าเว็บ: L[i, j] = ความน่าจะเป็นที่ผู้ใช้อยู่หน้า j แล้วคลิกไปหน้า i (คอลัมน์รวมเป็น 1)
L = np.array([[0, 0, 1, 0.5],
              [1/3, 0, 0, 0],
              [1/3, 0.5, 0, 0.5],
              [1/3, 0.5, 0, 0]])
print("columns sum to 1:", np.allclose(L.sum(0), 1))

def pagerank(L, d=0.85, tol=1e-10):
    n = len(L); M = d * L + (1 - d) / n * np.ones((n, n))     # d = โอกาสที่จะคลิกลิงก์ต่อ
    r = np.ones(n) / n; hist = [r]
    for it in range(1, 1000):
        r2 = M @ r; hist.append(r2)
        if np.abs(r2 - r).sum() < tol: break
        r = r2
    return r2, it, np.array(hist), M

for d in (0.5, 0.85, 0.99):
    r, it, hist, M = pagerank(L, d)
    w = np.sort(np.abs(np.linalg.eigvals(M)))[::-1]
    print(f"d = {d:4.2f}: PageRank = {r.round(4)}  rank order = {np.argsort(-r)}  iterations = {it:3d}  |lambda2| = {w[1]:.3f}")

r, it, hist, M = pagerank(L, 0.85)
w, V = eig(M); v = V[:, np.argmax(w.real)].real; v /= v.sum()
print("eigenvector for lambda = 1:", v.round(4), " matches power iteration:", np.allclose(v, r, atol=1e-8))

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for d in (0.5, 0.85, 0.99):
    _, _, h, _ = pagerank(L, d); err = np.abs(h - h[-1]).sum(1) + 1e-16
    ax[0].semilogy(err, label=f"d = {d}")
ax[0].set_xlabel("iteration"); ax[0].set_ylabel("distance to final"); ax[0].legend(); ax[0].grid(True)
ax[0].set_title("larger damping d, slower convergence")
ax[1].bar(list("ABCD"), pagerank(L, 0.85)[0]); ax[1].set_title("PageRank (d = 0.85)"); ax[1].set_ylabel("score")
plt.tight_layout(); plt.show()
