import numpy as np
import scipy.linalg as sla

# ข้อ 1: กำจัดด้วยมือ A = [[2,1],[4,5]]  ->  L = [[1,0],[2,1]], U = [[2,1],[0,3]]
A = np.array([[2., 1], [4, 5]]); P, L, U = sla.lu(A)
print("1) L =", L.tolist()," U =", U.tolist(), " P =", P.tolist())
# ข้อ 2: นับการคูณ/หาร: n^3/3
for n in (100, 1000): print(f"2) n={n}: about n^3/3 = {n**3/3:.3e} multiplications")
# ข้อ 3: residual vs error
A = np.array([[1., 1], [1, 1.0001]]); xt = np.array([1., 1]); b = A @ xt; x = np.array([2., 0])
print("3) residual =", f"{np.linalg.norm(b - A @ x):.1e}", " error =", round(float(np.linalg.norm(x - xt)), 4), " cond =", f"{np.linalg.cond(A):.1e}")

# ข้อ 4: Jacobi/GS บนระบบ 3x3
A = np.array([[10., -1, 2], [-1, 11, -1], [2, -1, 10]]); b = np.array([6., 25, -11])
x = np.zeros(3)
for k in range(1, 100):
    x = (b - (A - np.diag(np.diag(A))) @ x) / np.diag(A)
    if np.linalg.norm(b - A @ x) < 1e-8: break
print("4) Jacobi iterations =", k, " x =", x.round(6), " exact =", np.linalg.solve(A, b).round(6))
# Gauss-Seidel
x = np.zeros(3)
for k in range(1, 100):
    for i in range(3): x[i] = (b[i] - A[i, :i] @ x[:i] - A[i, i+1:] @ x[i+1:]) / A[i, i]
    if np.linalg.norm(b - A @ x) < 1e-8: break
print("   Gauss-Seidel iterations =", k)

# ข้อ 5: ω optimal ของ 1D Poisson n = 20
n = 20; T = 2*np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
rj = np.cos(np.pi / (n + 1)); w = 2 / (1 + np.sqrt(1 - rj**2))
print(f"5) n=20: rho_J = cos(pi/21) = {rj:.5f}, omega_opt = {w:.4f}, rho_SOR = {w-1:.4f}")

# ข้อ 6: CG iterations เมื่อ kappa = 100 และ 10000 (เทียบกับ 0.5 sqrt(kappa) ln(2/tol))
for kappa in (100, 10000): print(f"6) kappa={kappa}: bound = {0.5*np.sqrt(kappa)*np.log(2/1e-8):.0f} iterations for 1e-8")

# ข้อ 7: normal equations vs QR ที่ดีกรี 10
x = np.linspace(0, 1, 60); c_true = np.arange(1, 12, dtype=float); V = np.vander(x, 11, increasing=True); y = V @ c_true
c_ne = np.linalg.solve(V.T @ V, V.T @ y); Q, R = np.linalg.qr(V); c_qr = np.linalg.solve(R, Q.T @ y)
print("7) deg 10 error normal eq:", f"{np.linalg.norm(c_ne-c_true)/np.linalg.norm(c_true):.1e}", " QR:", f"{np.linalg.norm(c_qr-c_true)/np.linalg.norm(c_true):.1e}")

# ข้อ 8: ปรับสเกลก่อน solve: A = S B S
rng = np.random.default_rng(3); B = rng.normal(size=(30, 30)) + 30*np.eye(30); S = np.diag(np.logspace(0, 6, 30)); A = S @ B @ S
Dr = np.diag(1 / np.max(np.abs(A), axis=1)); Dc = np.diag(1 / np.max(np.abs(Dr @ A), axis=0))
print("8) cond before scaling:", f"{np.linalg.cond(A):.1e}", " after row/column scaling:", f"{np.linalg.cond(Dr @ A @ Dc):.1e}")
