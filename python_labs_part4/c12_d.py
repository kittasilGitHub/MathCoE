import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

rng = np.random.default_rng(8)
x = np.linspace(0, 10, 30); y = 2.0 + 0.5 * x + rng.normal(0, 0.3, x.size)
y_out = y.copy(); y_out[[22, 25, 28]] += np.array([6.0, 7.0, 8.0])           # ข้อมูลผิดปกติ 3 จุดจาก 30
A = np.column_stack([np.ones_like(x), x])
ls_clean = np.linalg.lstsq(A, y, rcond=None)[0]; ls_out = np.linalg.lstsq(A, y_out, rcond=None)[0]
print("true (intercept, slope) = (2.0, 0.5)")
print("least squares, clean data  :", ls_clean.round(3)); print("least squares, 3 outliers  :", ls_out.round(3))

# Huber / soft-L1 ด้วย IRLS  (least_squares loss="huber") และ L1 (least absolute deviations)
fun = lambda c: A @ c - y_out
hub = least_squares(fun, ls_out, loss="huber", f_scale=0.5).x; print("Huber robust fit           :", hub.round(3))
# L1 ด้วย IRLS ทำมือ: น้ำหนัก w = 1 / max(|r|, eps)
c = ls_out.copy()
for _ in range(50):
    w = 1 / np.maximum(np.abs(A @ c - y_out), 1e-6); c = np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * y_out))
print("L1 (IRLS, median-like) fit :", c.round(3))
# RANSAC เล็กๆ: สุ่มคู่จุดแล้วนับจุดที่เข้ากับเส้น
best = None; rg = np.random.default_rng(0)
for _ in range(200):
    i, j = rg.choice(x.size, 2, replace=False)
    if x[i] == x[j]: continue
    b1 = (y_out[j] - y_out[i]) / (x[j] - x[i]); b0 = y_out[i] - b1 * x[i]; inl = np.abs(y_out - (b0 + b1 * x)) < 1.0
    if best is None or inl.sum() > best[0].sum(): best = (inl, b0, b1)
inl = best[0]; c_r = np.linalg.lstsq(A[inl], y_out[inl], rcond=None)[0]
print("RANSAC inliers:", int(inl.sum()), "of 30; refit on inliers:", c_r.round(3), " outliers detected at indices", np.where(~inl)[0].tolist())
# เมทริกซ์ hat: leverage ของจุดข้อมูล (จุดที่ x ไกลศูนย์กลางมี leverage สูง)
H = A @ np.linalg.solve(A.T @ A, A.T); lev = np.diag(H); print("leverage: sum =", round(float(lev.sum()), 3), "(= number of parameters)  max =", round(float(lev.max()), 3), " min =", round(float(lev.min()), 3))
# จุดผิดปกติที่ปลาย x (leverage สูง) ทำลาย LS มากกว่า
y2 = y.copy(); y2[0] += 6.0; y3 = y.copy(); y3[15] += 6.0
print("same +6 shift at x=0 (high leverage): slope =", round(float(np.linalg.lstsq(A, y2, rcond=None)[0][1]), 3), "  at x~5 (low leverage): slope =", round(float(np.linalg.lstsq(A, y3, rcond=None)[0][1]), 3), " (true 0.5)")

fig, ax = plt.subplots(1, 1, figsize=(9, 4))
ax.plot(x, y_out, "ko", ms=4); ax.plot(x[[22, 25, 28]], y_out[[22, 25, 28]], "ro", ms=8, mfc="none")
xx = np.array([0, 10.]); ax.plot(xx, ls_out[0] + ls_out[1] * xx, "r", label="least squares (pulled by outliers)"); ax.plot(xx, hub[0] + hub[1] * xx, "g", label="Huber"); ax.plot(xx, 2 + 0.5 * xx, "b:", label="truth")
ax.legend(fontsize=8); ax.grid(alpha=.3); ax.set_title("3 outliers out of 30 points", fontsize=9)
plt.tight_layout(); plt.show()
