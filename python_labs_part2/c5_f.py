import numpy as np
import matplotlib.pyplot as plt

# ระบบเกินกำหนด: 12 จุดวัดจากเซนเซอร์ที่คาดว่าสัมพันธ์เป็นเส้นตรง y = a x + b
rng = np.random.default_rng(3)
x = np.linspace(0, 5, 12); y = 2.0 * x + 1.0 + rng.normal(0, 0.4, 12)
A = np.c_[x, np.ones_like(x)]                   # 12 สมการ 2 ตัวแปร: หาไม่ได้ทุกสมการพร้อมกัน
print("A shape:", A.shape, " rank:", np.linalg.matrix_rank(A))

# normal equations A^T A c = A^T y  เทียบกับ lstsq และ polyfit
c1 = np.linalg.solve(A.T @ A, A.T @ y)
c2 = np.linalg.lstsq(A, y, rcond=None)[0]
c3 = np.polyfit(x, y, 1)
print("normal eq:", c1.round(4), " lstsq:", c2.round(4), " polyfit:", c3.round(4))
r = y - A @ c2
print("A^T r = 0:", bool(np.allclose(A.T @ r, 0)), " (residual is orthogonal to every column of A)")
print("RMS residual =", round(np.sqrt(np.mean(r**2)), 4))

# กรณีไม่มีคำตอบ  x + 2y = 3 , 2x + 4y = 7  : คำตอบกำลังสองน้อยที่สุด = โปรเจกต์ b ลงบน column space
S = np.array([[1., 2], [2, 4]]); c = np.array([3., 7])
sol = np.linalg.lstsq(S, c, rcond=None)[0]
print("inconsistent system: x =", sol.round(4), " S x =", (S @ sol).round(4), " (projection of b)")
print("hand: projection of b onto (1,2) =", ((c @ [1, 2]) / 5 * np.array([1, 2.])).round(4))

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].plot(x, y, "o", label="data"); ax[0].plot(x, A @ c2, "r-", label=f"y = {c2[0]:.2f}x + {c2[1]:.2f}")
for xi, yi, yf in zip(x, y, A @ c2): ax[0].plot([xi, xi], [yi, yf], "gray", lw=0.8)
ax[0].legend(); ax[0].set_title("least squares line and residuals")
ax[1].stem(x, r); ax[1].axhline(0, color="k", lw=0.5); ax[1].set_title("residuals r = y - Ac"); ax[1].set_xlabel("x")
plt.tight_layout(); plt.show()
