import numpy as np
import matplotlib.pyplot as plt

# ข้อมูล 5 จุด  (x, y)  -> หาเส้นตรง y = a + b x ที่ทำให้ sum of squared residuals น้อยที่สุด
x = np.array([1., 2, 3, 4, 5]); y = np.array([2.2, 2.8, 4.5, 3.7, 5.8])
A = np.column_stack([np.ones_like(x), x])
# normal equations: (A^T A) c = A^T y
AtA = A.T @ A; Aty = A.T @ y; print("A^T A =", AtA.tolist(), " A^T y =", Aty.tolist())
c = np.linalg.solve(AtA, Aty); print("intercept a = %.4f, slope b = %.4f" % tuple(c))
# สูตรปิดของเส้นตรง: b = Sxy/Sxx, a = ybar - b xbar
xb, yb = x.mean(), y.mean(); b = np.sum((x - xb) * (y - yb)) / np.sum((x - xb)**2); a = yb - b * xb
print("closed form: a = %.4f, b = %.4f" % (a, b))
r = y - A @ c
print("residuals:", r.round(4), " sum =", round(float(r.sum()), 12), " A^T r =", (A.T @ r).round(12))
print("SSE = %.4f  RMSE = %.4f" % (r @ r, np.sqrt(np.mean(r**2))))
SST = np.sum((y - yb)**2); print("R^2 = 1 - SSE/SST = %.4f  (SST = %.4f)" % (1 - (r @ r) / SST, SST))
print("np.polyfit agrees:", np.allclose(np.polyfit(x, y, 1)[::-1], c))

# ภาพเรขาคณิต: A c = proj ของ y บน column space ของ A  (บทที่ 3 และ 6) : residual ตั้งฉากกับ column space
Q, R = np.linalg.qr(A); proj = Q @ (Q.T @ y)
print("projection of y onto col(A) equals A c:", np.allclose(proj, A @ c), "   |y|^2 = |proj|^2 + |r|^2:", np.isclose(y @ y, proj @ proj + r @ r))
# ทำไมต้องกำลังสอง: ลองเส้นอื่นที่ผ่าน (xbar, ybar)
print("SSE of a few other lines through (xbar,ybar):", [round(float(np.sum((y - (yb + s * (x - xb)))**2)), 3) for s in (0.2, 0.5, b, 1.0, 1.4)], " (minimum at slope b)")
# ข้อมูลที่มีหลายตัวแปรอิสระ: y = c0 + c1 x1 + c2 x2
rng = np.random.default_rng(0); X = rng.normal(size=(100, 2)); yy = 1 + 2 * X[:, 0] - 3 * X[:, 1] + rng.normal(0, 0.3, 100)
cc = np.linalg.lstsq(np.column_stack([np.ones(100), X]), yy, rcond=None)[0]; print("2-variable regression coefficients (true 1, 2, -3):", cc.round(3))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
ax[0].plot(x, y, "ko"); xx = np.linspace(0.5, 5.5, 10); ax[0].plot(xx, c[0] + c[1] * xx, "r", label=f"y = {c[0]:.3f} + {c[1]:.3f} x")
for xi, yi, ri in zip(x, y, r): ax[0].plot([xi, xi], [yi, yi - ri], "b:", lw=1)
ax[0].legend(); ax[0].set_title("least squares line; dotted = residuals", fontsize=9); ax[0].grid(alpha=.3)
slopes = np.linspace(-0.5, 2.0, 100); ax[1].plot(slopes, [np.sum((y - (yb + s * (x - xb)))**2) for s in slopes]); ax[1].axvline(b, color="r", ls="--"); ax[1].set_xlabel("slope"); ax[1].set_ylabel("SSE"); ax[1].set_title("SSE is a parabola in the slope: unique minimum", fontsize=9); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.show()
