import numpy as np
from scipy.linalg import lu, hilbert

A = np.array([[2, 1, 1], [4, -6, 0], [-2, 7, 2]], float); b = np.array([5, -2, 9], float)
P, L, U = lu(A); print(np.allclose(P @ L @ U, A))
print(np.linalg.solve(A, b))                                 # [1. 1. 2.]

# Condition number: Hilbert matrix
for n in (4, 8, 12):
    H = hilbert(n); xtrue = np.ones(n); bb = H @ xtrue
    x = np.linalg.solve(H, bb)
    print(n, f"cond={np.linalg.cond(H):.2e}", f"error={np.linalg.norm(x - xtrue):.2e}")

# Jacobi และ Gauss-Seidel
A = np.array([[10, -1, 2], [-1, 11, -1], [2, -1, 10]], float); b = np.array([6, 25, -11], float)
def jacobi(A, b, it=25):
    x = np.zeros_like(b); D = np.diag(A); R = A - np.diagflat(D)
    for _ in range(it): x = (b - R @ x) / D
    return x
def gauss_seidel(A, b, it=25):
    x = np.zeros_like(b)
    for _ in range(it):
        for i in range(len(b)):
            x[i] = (b[i] - A[i, :i] @ x[:i] - A[i, i+1:] @ x[i+1:]) / A[i, i]
    return x
x_true = np.linalg.solve(A, b)
for it in (3, 6, 12):
    print(it, np.linalg.norm(jacobi(A, b, it) - x_true).round(8), np.linalg.norm(gauss_seidel(A, b, it) - x_true).round(8))

# ไม่ diagonally dominant -> Jacobi ไม่ลู่เข้า
B = np.array([[1, 3], [4, 1]], float); c = np.array([4, 5], float)
print(np.linalg.norm(jacobi(B, c, 20) - np.linalg.solve(B, c)))   # ใหญ่ขึ้นเรื่อยๆ
print("spectral radius =", max(abs(np.linalg.eigvals(-np.linalg.inv(np.diag(np.diag(B))) @ (B - np.diag(np.diag(B)))))))
