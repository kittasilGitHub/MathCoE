import numpy as np

# อันดับ = จำนวนทิศทางอิสระ  rank 1 = ทุกแถวเป็นผลคูณของแถวเดียว
M = np.array([[1, 2, 3], [2, 4, 6], [1, 0, 1]])
print("rank M =", np.linalg.matrix_rank(M), "  det M =", round(np.linalg.det(M), 10))
u = np.array([[1.], [2.], [3.]]); v = np.array([[4., 5., 6.]])
print("outer product u v has rank", np.linalg.matrix_rank(u @ v))

# เมทริกซ์ 100 x 100 ที่มี rank 5  (A = U V โดย U เป็น 100x5, V เป็น 5x100)
rng = np.random.default_rng(0)
U, V = rng.normal(size=(100, 5)), rng.normal(size=(5, 100))
A = U @ V
print("rank of 100x100 matrix built from 5 factors =", np.linalg.matrix_rank(A))
s = np.linalg.svd(A, compute_uv=False)
print("singular values 1..7:", s[:7].round(2))
print("storage: full =", A.size, " factors =", U.size + V.size)

# เมื่อมีนอยส์ อันดับ "ตัวเลข" ขึ้นกับเกณฑ์ที่เราเลือก
An = A + 1e-6 * rng.normal(size=A.shape)
sn = np.linalg.svd(An, compute_uv=False)
print("noisy: exact rank by default tol =", np.linalg.matrix_rank(An),
      "  rank by tol 1e-3 =", np.linalg.matrix_rank(An, tol=1e-3))
print("gap between s5 and s6:", sn[4].round(2), "->", sn[5].round(6))
