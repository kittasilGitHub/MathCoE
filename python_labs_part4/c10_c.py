import numpy as np
import matplotlib.pyplot as plt

def jacobi(A, b, x0, tol, maxit=100000):
    D = np.diag(A); R = A - np.diagflat(D); x = x0.copy(); hist = []
    for k in range(maxit):
        x = (b - R @ x) / D; r = np.linalg.norm(b - A @ x); hist.append(r)
        if r < tol: break
    return x, hist
def gauss_seidel(A, b, x0, tol, omega=1.0, maxit=100000):
    n = len(b); x = x0.copy(); hist = []
    for k in range(maxit):
        for i in range(n):
            s = A[i, :i] @ x[:i] + A[i, i+1:] @ x[i+1:]
            x[i] = (1 - omega) * x[i] + omega * (b[i] - s) / A[i, i]
        r = np.linalg.norm(b - A @ x); hist.append(r)
        if r < tol: break
    return x, hist

# ระบบตัวอย่าง: 1D Poisson  -u'' = f  แบบจุด n จุด -> tridiagonal(-1, 2, -1)
n = 50
A = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1); b = np.ones(n); xs = np.linalg.solve(A, b)

# เมทริกซ์ iteration และ spectral radius (บทที่ 7)
D = np.diag(np.diag(A)); L = np.tril(A, -1); U = np.triu(A, 1)
G_j = -np.linalg.solve(D, L + U); G_gs = -np.linalg.solve(D + L, U)
rho = lambda G: np.max(np.abs(np.linalg.eigvals(G)))
rj, rg = rho(G_j), rho(G_gs)
print(f"rho(Jacobi) = {rj:.5f}   rho(Gauss-Seidel) = {rg:.5f}   rho_GS = rho_J^2: {np.isclose(rg, rj**2)}")
w_opt = 2 / (1 + np.sqrt(1 - rj**2)); G_sor = lambda w: np.linalg.solve(D + w * L, (1 - w) * D - w * U)
print(f"optimal omega = 2/(1+sqrt(1-rho_J^2)) = {w_opt:.4f}   rho(SOR) = {rho(G_sor(w_opt)):.4f}  (theory omega-1 = {w_opt-1:.4f})")

tol = 1e-8 * np.linalg.norm(b); x0 = np.zeros(n)
_, hj = jacobi(A, b, x0, tol); _, hg = gauss_seidel(A, b, x0, tol); _, hs = gauss_seidel(A, b, x0, tol, omega=w_opt)
print("iterations to reduce residual to 1e-8 relative:  Jacobi =", len(hj), " Gauss-Seidel =", len(hg), " SOR(omega_opt) =", len(hs))
print("predicted:  ln(1e-8)/ln(rho): Jacobi =", int(np.ceil(np.log(1e-8) / np.log(rj))), " GS =", int(np.ceil(np.log(1e-8) / np.log(rg))))

# เงื่อนไขพอเพียง: diagonal dominance  |a_ii| > sum_{j!=i} |a_ij|
B = np.array([[3., 1, 1], [1, 4, 2], [0, 1, 5]]); print("strictly diagonally dominant:", all(np.abs(np.diag(B)) > np.abs(B).sum(1) - np.abs(np.diag(B))))
C = np.array([[1., 3], [4, 1]])           # ไม่ dominant (สลับแถวแล้ว dominant ได้)
Dc = np.diag(np.diag(C)); Gc = -np.linalg.solve(Dc, C - Dc); print("C: rho(Jacobi) =", round(rho(Gc), 3), "-> diverges;  after swapping rows rho =", round(rho(-np.linalg.solve(np.diag(np.diag(C[::-1])), C[::-1] - np.diag(np.diag(C[::-1])))), 3))
E_ = np.array([[2.0, -1], [-1, 2]]); print("check: x* from iteration", gauss_seidel(E_, np.array([1., 1.]), np.zeros(2), 1e-12)[0].round(6), "exact", np.linalg.solve(E_, [1., 1.]).round(6))
print("final error of Gauss-Seidel solution:", f"{np.abs(gauss_seidel(A, b, x0, tol)[0] - xs).max():.1e}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for h, lbl in [(hj, "Jacobi"), (hg, "Gauss-Seidel"), (hs, f"SOR (omega={w_opt:.2f})")]: ax[0].semilogy(h, label=lbl)
ax[0].set_xlabel("iteration"); ax[0].set_ylabel("residual norm"); ax[0].legend(fontsize=8); ax[0].set_title(f"tridiagonal system, n = {n}", fontsize=9); ax[0].grid(True, which="both", alpha=.3)
ws = np.linspace(0.5, 1.99, 60); ax[1].plot(ws, [rho(G_sor(w)) for w in ws]); ax[1].axvline(w_opt, color="r", ls="--")
ax[1].set_xlabel("omega"); ax[1].set_ylabel("spectral radius of SOR iteration matrix"); ax[1].set_title("one best omega: rho drops sharply near it", fontsize=9)
plt.tight_layout(); plt.show()
