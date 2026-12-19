import numpy as np
import matplotlib.pyplot as plt

# (1) วงจรสามลูปตามโจทย์: 4 i1 - i2 = 10, -i1 + 5 i2 - 2 i3 = 0, -2 i2 + 6 i3 = 6
A = np.array([[4, -1, 0], [-1, 5, -2], [0, -2, 6]], float)
V = np.array([10, 0, 6], float)
i = np.linalg.solve(A, V)
print("loop currents (A) =", i.round(4))
print("residual small:", bool(np.abs(A @ i - V).max() < 1e-12))
print("power from sources =", round(V @ i, 4), "W   power in resistors i^T A i =", round(i @ A @ i, 4), "W")

# (2) บันไดตัวต้านทาน 30 ลูป  R = 1, ตัวต้านทานร่วม Rs = 2, แหล่งจ่าย 10 V ที่ลูปแรก
n, R, Rs = 30, 1.0, 2.0
A = np.zeros((n, n))
for k in range(n):
    A[k, k] = 2 * R + 2 * Rs
    if k: A[k, k - 1] = -Rs
    if k < n - 1: A[k, k + 1] = -Rs
A[-1, -1] = 2 * R + Rs                       # ลูปสุดท้ายไม่มีตัวต้านทานร่วมด้านขวา
V = np.zeros(n); V[0] = 10
cur = np.linalg.solve(A, V)
print("first currents (A):", cur[:4].round(4))
print("ratio i2/i1 =", round(cur[1] / cur[0], 4), "  i3/i2 =", round(cur[2] / cur[1], 4),
      "  theory (3 - sqrt5)/2 =", round((3 - np.sqrt(5)) / 2, 4))
print("symmetric:", np.allclose(A, A.T), "  tridiagonal nonzeros =", np.count_nonzero(A), "of", A.size)

plt.figure(figsize=(5, 3.2))
plt.semilogy(np.arange(1, n + 1), cur, "o-", ms=3)
plt.xlabel("loop number"); plt.ylabel("loop current (A)"); plt.grid(True)
plt.title("ladder network: current decays geometrically")
plt.tight_layout(); plt.show()
