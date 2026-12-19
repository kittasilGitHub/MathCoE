import numpy as np
import matplotlib.pyplot as plt

def cg(A, b, tol=1e-10, M_inv=None, maxit=5000):
    """Conjugate gradient (A สมมาตรบวกแน่นอน) ; M_inv = ฟังก์ชัน preconditioner"""
    x = np.zeros_like(b); r = b - A @ x; z = r if M_inv is None else M_inv(r); p = z.copy(); rz = r @ z; hist = [np.linalg.norm(r)]
    for k in range(maxit):
        Ap = A @ p; alpha = rz / (p @ Ap); x += alpha * p; r -= alpha * Ap; hist.append(np.linalg.norm(r))
        if hist[-1] < tol * hist[0]: break
        z = r if M_inv is None else M_inv(r); rz_new = r @ z; p = z + (rz_new / rz) * p; rz = rz_new
    return x, hist

# ระบบสมมาตรบวกแน่นอน n = 200 เลือกค่าเฉพาะเองเพื่อเห็นผล condition number
rng = np.random.default_rng(2); n = 200
Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
print("kappa    CG iterations   theoretical bound 0.5*sqrt(kappa)*ln(2/1e-10)   error vs solve")
res = {}
for kappa in (10, 100, 1000, 10000):
    A = Q @ np.diag(np.linspace(1, kappa, n)) @ Q.T; b = rng.normal(size=n)
    x, h = cg(A, b); res[kappa] = h
    print(f"{kappa:6d}  {len(h)-1:8d}      {0.5*np.sqrt(kappa)*np.log(2/1e-10):8.0f}      {np.linalg.norm(x - np.linalg.solve(A, b)):.1e}")

# CG ให้คำตอบแม่นยำในไม่เกิน n รอบ (ถ้าไม่มี round-off) และค่าเฉพาะที่รวมกลุ่มลู่เข้าเร็ว
A_c = Q @ np.diag(np.repeat([1.0, 2.0, 3.0], [70, 70, 60])) @ Q.T; x, h = cg(A_c, b)
print("matrix with only 3 distinct eigenvalues: CG iterations =", len(h) - 1, "(n = 200)")

# Preconditioning: เมทริกซ์ที่แถวต่างขนาดกันมาก  A = S B S  (S = diag ขนาด 1..1e3)
B = np.diag(np.full(n, 4.0)) + np.diag(np.full(n - 1, -1.0), 1) + np.diag(np.full(n - 1, -1.0), -1)
S = np.diag(np.logspace(0, 3, n)); A = S @ B @ S; b = rng.normal(size=n)
print("badly scaled system: cond(A) =", f"{np.linalg.cond(A):.1e}")
d = np.diag(A); x1, h1 = cg(A, b, maxit=3000); x2, h2 = cg(A, b, M_inv=lambda r: r / d)
Ds = np.diag(1 / np.sqrt(d)); print("cond of Jacobi-preconditioned D^-1/2 A D^-1/2 =", f"{np.linalg.cond(Ds @ A @ Ds):.1f}")
print("iterations to 1e-10:  plain CG =", len(h1) - 1, "(final relative residual", f"{h1[-1]/h1[0]:.1e}),", "  Jacobi-preconditioned CG =", len(h2) - 1)
print("solution agreement of preconditioned CG vs solve (relative):", f"{np.linalg.norm(x2 - np.linalg.solve(A, b)) / np.linalg.norm(x2):.1e}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for k, h in res.items(): ax[0].semilogy(np.array(h) / h[0], label=f"kappa = {k}")
ax[0].set_xlabel("iteration"); ax[0].set_ylabel("relative residual"); ax[0].legend(fontsize=8); ax[0].set_title("CG: larger kappa needs more iterations", fontsize=9); ax[0].grid(True, which="both", alpha=.3)
ax[1].semilogy(np.array(h1) / h1[0], label="plain CG"); ax[1].semilogy(np.array(h2) / h2[0], label="Jacobi-preconditioned")
ax[1].set_xlabel("iteration"); ax[1].legend(fontsize=8); ax[1].set_title("a diagonal preconditioner fixes bad scaling", fontsize=9); ax[1].grid(True, which="both", alpha=.3)
plt.tight_layout(); plt.show()
