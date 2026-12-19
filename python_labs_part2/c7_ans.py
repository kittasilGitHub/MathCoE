import numpy as np

def eig(M):
    w, V = np.linalg.eig(M)
    return (w.real, V.real) if np.all(np.abs(w.imag) < 1e-12) else (w, V)

# ข้อ 1-2: [[4,1],[2,3]] : lambda^2 - 7 lambda + 10 = 0
N = np.array([[4., 1.], [2., 3.]]); w, V = eig(N)
print("ex1: eigenvalues =", w, " trace =", np.trace(N), " det =", np.linalg.det(N).round(6))
S = np.array([[2., 1.], [1., 2.]])
print("ex2: S @ (1,1) =", S @ [1, 1], " S @ (1,-1) =", S @ [1, -1])

# ข้อ 3: Markov 2 สถานะ
P = np.array([[0.9, 0.1], [0.5, 0.5]]); w, V = eig(P.T); pi = V[:, np.argmax(w)]; pi = pi / pi.sum()
print("ex3: stationary =", pi.round(4))

# ข้อ 4: PageRank damping 0.5 และ 0.99 (จำนวนรอบ)
L = np.array([[0, 0, 1, 0.5], [1/3, 0, 0, 0], [1/3, 0.5, 0, 0.5], [1/3, 0.5, 0, 0]])
for d in (0.5, 0.99):
    M = d * L + (1 - d) / 4; r = np.ones(4) / 4
    for it in range(1, 2000):
        r2 = M @ r
        if np.abs(r2 - r).sum() < 1e-10: break
        r = r2
    print(f"ex4: d={d}: iterations={it}  order={np.argsort(-r2)}  r={r2.round(4)}")

# ข้อ 5: Binet กับตัวเลขใหญ่ (F(80) แม่นยำกี่หลัก)
phi = (1 + 5**0.5) / 2; a, b = 0, 1
for _ in range(80): a, b = b, a + b
print("ex5: F(80) exact =", a, " Binet =", f"{phi**80 / 5**0.5:.6e}", " rel.err =", f"{abs(phi**80 / 5**0.5 - a) / a:.1e}")

# ข้อ 6: PCA ของข้อมูล 4 มิติที่ทราบ covariance
rng = np.random.default_rng(1)
Cov = np.array([[4., 2, 0.5, 0], [2, 3, 0.2, 0], [0.5, 0.2, 1, 0.1], [0, 0, 0.1, 0.5]])
X = rng.multivariate_normal(np.zeros(4), Cov, 5000); Xc = X - X.mean(0)
lam = np.linalg.eigvalsh(np.cov(Xc.T))[::-1]; r = lam / lam.sum()
print("ex6: explained ratio =", r.round(3), " first two cumulative =", r[:2].sum().round(3))

# ข้อ 7: เมทริกซ์ไม่ปกติ norm โตชั่วคราว
Nn = np.array([[0.9, 5.0], [0.0, 0.8]]); norms = [np.linalg.norm(np.linalg.matrix_power(Nn, k), 2) for k in range(60)]
print("ex7: rho =", max(abs(np.linalg.eigvals(Nn))), " max ||N^k|| =", round(max(norms), 2), " at k =", int(np.argmax(norms)))

# ข้อ 8: eigh (สมมาตร) ให้เวกเตอร์ตั้งฉาก แต่เมทริกซ์ทั่วไปไม่
R = rng.normal(size=(4, 4)); Ssym = R + R.T
_, Q = np.linalg.eigh(Ssym); _, Qn = eig(R)
print("ex8: symmetric Q^T Q = I:", np.allclose(Q.T @ Q, np.eye(4)),
      "  general: V^H V = I:", np.allclose(Qn.conj().T @ Qn, np.eye(4)))
