import numpy as np
import matplotlib.pyplot as plt

# ระบบ x[k+1] = A x[k] : เสถียรเมื่อ spectral radius rho(A) = max |lambda| < 1
cases = {"stable spiral": np.array([[0.8, -0.5], [0.5, 0.8]]),
         "stable node": np.array([[0.9, 0.0], [0.0, 0.5]]),
         "unstable": np.array([[1.1, 0.0], [0.0, 0.5]]),
         "saddle": np.array([[1.2, 0.1], [0.0, 0.6]])}
fig, ax = plt.subplots(1, 4, figsize=(12, 3.0))
for a, (name, A) in zip(ax, cases.items()):
    w = np.linalg.eigvals(A); rho = np.max(np.abs(w))
    print(f"{name:14s} eigenvalues = {np.round(w, 3)}  rho = {rho:.3f}  stable: {rho < 1}")
    for ang in np.radians((0, 60, 120, 200, 280)):
        x = np.array([np.cos(ang), np.sin(ang)]); tr = [x]
        for _ in range(30): x = A @ x; tr.append(x)
        tr = np.array(tr); a.plot(*tr.T, ".-", ms=3, lw=0.8)
    a.set_title(f"{name}\nrho = {rho:.2f}", fontsize=8); a.grid(True); a.set_xlim(-3, 3); a.set_ylim(-3, 3)
plt.tight_layout(); plt.show()

# การประยุกต์: วิธีทำซ้ำของ Jacobi แก้ Ax = b  x <- D^-1 (b - (L+U) x) = G x + c  ลู่เข้าเมื่อ rho(G) < 1
A = np.array([[4., -1, 0], [-1, 5, -2], [0, -2, 6]]); b = np.array([10., 0, 6])
D = np.diag(np.diag(A)); G = np.linalg.solve(D, D - A)
rho = np.max(np.abs(np.linalg.eigvals(G)))
print("Jacobi iteration matrix: rho =", round(rho, 4))
x = np.zeros(3); exact = np.linalg.solve(A, b); errs = []
for k in range(30):
    x = np.linalg.solve(D, b - (A - D) @ x); errs.append(np.linalg.norm(x - exact))
print("error after 5, 10, 20 steps:", [f"{errs[i]:.1e}" for i in (4, 9, 19)])
print("measured error ratio per step ~", round(errs[19] / errs[18], 4), "(should approach rho)")
print("steps to reach 1e-8:", int(np.argmax(np.array(errs) < 1e-8)) + 1, " predicted:", int(np.ceil(np.log(1e-8 / errs[0]) / np.log(rho))) + 1)

# เมทริกซ์ไม่ปกติ (non-normal): rho < 1 แต่ norm อาจโตก่อนแล้วจึงลด
N = np.array([[0.9, 5.0], [0.0, 0.8]])
norms = [np.linalg.norm(np.linalg.matrix_power(N, k), 2) for k in range(60)]
print("non-normal N: rho =", np.max(np.abs(np.linalg.eigvals(N))), " max ||N^k|| =", round(max(norms), 2),
      " at k =", int(np.argmax(norms)), " ||N^59|| =", round(norms[59], 4))
