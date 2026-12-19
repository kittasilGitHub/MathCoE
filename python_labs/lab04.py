import numpy as np

A = np.array([[2, 1], [1, 3]]); B = np.array([[0, 1], [1, 0]])
print(A @ B, "\n", B @ A)             # คูณไม่ commutative
print("det A =", round(np.linalg.det(A), 6))   # 5.0

# ตรวจ: det = สเกลของพื้นที่  (หน่วยสี่เหลี่ยมจัตุรัส -> parallelogram)
print("area scale =", abs(np.linalg.det(A)))

# Rank
M = np.array([[1, 2, 3], [2, 4, 6], [1, 0, 1]])
print("rank M =", np.linalg.matrix_rank(M), " det M =", round(np.linalg.det(M), 6))  # 2, 0.0

# คูณเมทริกซ์แบบวนลูปเทียบกับ @ (นับ 2n^3 flops)
def matmul(A, B):
    n, m, p = A.shape[0], A.shape[1], B.shape[1]
    C = np.zeros((n, p))
    for i in range(n):
        for j in range(p):
            for k in range(m):
                C[i, j] += A[i, k] * B[k, j]
    return C
X, Y = np.random.rand(30, 30), np.random.rand(30, 30)
print("max diff =", np.abs(matmul(X, Y) - X @ Y).max() < 1e-12)  # True

# ประยุกต์: บีบอัดภาพด้วย low-rank (SVD)
img = np.outer(np.arange(1, 9), np.arange(1, 9)) + np.eye(8)
U, s, Vt = np.linalg.svd(img)
k = 2; low = U[:, :k] * s[:k] @ Vt[:k]
print("error rank-2 =", round(np.linalg.norm(img - low), 4))
