import time
import numpy as np

A = np.array([[2, 1], [1, 3]]); B = np.array([[0, 1], [1, 0]])
print("A @ B =\n", A @ B)                 # แถวของ A คูณคอลัมน์ของ B
print("B @ A =\n", B @ A)                 # ผลต่างกัน: การคูณเมทริกซ์ไม่สลับที่
print("A * B =\n", A * B)                 # คนละอย่าง: คูณทีละองค์ประกอบ (Hadamard)
print("(AB)^T == B^T A^T :", np.array_equal((A @ B).T, B.T @ A.T))

# ขนาด (shape): (m x n) @ (n x p) -> (m x p)
X = np.ones((4, 3)); Y = np.ones((3, 5))
print("shape of X @ Y =", (X @ Y).shape)
try:
    Y @ X
except ValueError as e:
    print("Y @ X fails:", str(e)[:48], "...")

# คูณเมทริกซ์ด้วยสามลูป: จำนวนการคูณ = m * n * p  (~ n^3 เมื่อเป็นเมทริกซ์จัตุรัส)
def matmul(A, B):
    n, m, p = A.shape[0], A.shape[1], B.shape[1]
    C = np.zeros((n, p))
    for i in range(n):
        for j in range(p):
            for k in range(m):
                C[i, j] += A[i, k] * B[k, j]
    return C

rng = np.random.default_rng(0)
P, Q = rng.random((60, 60)), rng.random((60, 60))
t0 = time.perf_counter(); C1 = matmul(P, Q); t1 = time.perf_counter(); C2 = P @ Q; t2 = time.perf_counter()
print("same result:", np.abs(C1 - C2).max() < 1e-12)
print("loop at least 50x slower than @ :", (t1 - t0) > 50 * (t2 - t1))
