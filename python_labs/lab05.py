import numpy as np

# วงจร 3 ลูป (KVL):  4 i1 - i2 = 10;  -i1 + 5 i2 - 2 i3 = 0;  -2 i2 + 6 i3 = 6
A = np.array([[4, -1, 0], [-1, 5, -2], [0, -2, 6]], float)
b = np.array([10, 0, 6], float)
print(np.linalg.solve(A, b))

# Gaussian elimination + back substitution (พร้อม partial pivoting)
def gauss(A, b):
    A, b = A.astype(float).copy(), b.astype(float).copy(); n = len(b)
    for k in range(n - 1):
        p = k + np.argmax(abs(A[k:, k])); A[[k, p]], b[[k, p]] = A[[p, k]], b[[p, k]]
        for i in range(k + 1, n):
            f = A[i, k] / A[k, k]; A[i, k:] -= f * A[k, k:]; b[i] -= f * b[k]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i+1:] @ x[i+1:]) / A[i, i]
    return x
print(np.allclose(gauss(A, b), np.linalg.solve(A, b)))   # True

# ระบบที่ไม่มีคำตอบเดียว
S = np.array([[1, 2], [2, 4]]); c = np.array([3, 7])
print("rank A =", np.linalg.matrix_rank(S), " rank [A|c] =", np.linalg.matrix_rank(np.c_[S, c]))  # 1, 2 -> ไม่มีคำตอบ
print(np.linalg.lstsq(S, c, rcond=None)[0])     # คำตอบ least squares

# GPS แบบ 2D: หาตำแหน่งจากระยะห่างสามจุด โดยลบสมการวงกลมเพื่อให้เป็นเชิงเส้น
P = np.array([[0, 0], [10, 0], [0, 10]], float)
true = np.array([3., 4.]); d = np.linalg.norm(P - true, axis=1)
A2 = 2 * (P[1:] - P[0]); b2 = d[0]**2 - d[1:]**2 + (P[1:]**2).sum(1) - (P[0]**2).sum()
print(np.linalg.solve(A2, b2))                  # [3. 4.]
