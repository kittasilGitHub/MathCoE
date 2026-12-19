import numpy as np

# Gaussian elimination ทีละขั้น: วงจรสามลูป
A = np.array([[4, -1, 0], [-1, 5, -2], [0, -2, 6]], float)
b = np.array([10, 0, 6], float)
M = np.c_[A, b]                         # augmented matrix [A | b]
print("start:\n", M.round(4))
for k in range(2):                      # กำจัดตัวแปรทีละคอลัมน์
    for i in range(k + 1, 3):
        f = M[i, k] / M[k, k]
        M[i] -= f * M[k]
    print(f"after column {k}:\n", M.round(4))
x = np.zeros(3)
for i in (2, 1, 0):                     # back substitution
    x[i] = (M[i, 3] - M[i, i + 1:3] @ x[i + 1:]) / M[i, i]
print("x =", x.round(4), " check residual =", np.abs(A @ x - b).max().round(12))

# ตัวเลือกหลัก (pivot) เล็กมาก ทำให้ผลพังถ้าไม่สลับแถว
def gauss(A, b, pivot):
    A, b = A.astype(float).copy(), b.astype(float).copy(); n = len(b)
    for k in range(n - 1):
        if pivot:
            p = k + np.argmax(abs(A[k:, k])); A[[k, p]], b[[k, p]] = A[[p, k]], b[[p, k]]
        for i in range(k + 1, n):
            f = A[i, k] / A[k, k]; A[i, k:] -= f * A[k, k:]; b[i] -= f * b[k]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    return x

A2 = np.array([[1e-20, 1.], [1., 1.]]); b2 = np.array([1., 2.])
print("true solution ~ [1, 1]")
print("no pivoting     :", gauss(A2, b2, False))
print("partial pivoting:", gauss(A2, b2, True))
print("np.linalg.solve :", np.linalg.solve(A2, b2))
