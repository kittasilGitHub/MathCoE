import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# แบบจำลองไม่เชิงเส้น: การคายประจุของตัวเก็บประจุ/แบตเตอรี่  y = A exp(-t/tau) + C
rng = np.random.default_rng(3)
t = np.linspace(0, 10, 40); A0, tau0, C0 = 5.0, 2.5, 1.0
y = A0 * np.exp(-t / tau0) + C0 + rng.normal(0, 0.1, t.size)
model = lambda t, A, tau, C: A * np.exp(-t / tau) + C

# Gauss-Newton: เอา residual r(p) = y - model แล้วแก้ least squares ของ J dp = r ซ้ำๆ  (J = Jacobian, บทที่ 8)
def jac(p):
    A, tau, C = p; e = np.exp(-t / tau)
    return np.column_stack([e, A * e * t / tau**2, np.ones_like(t)])        # d model / d(A, tau, C)
p = np.array([3.0, 1.0, 0.0]); print("Gauss-Newton:  iter  parameters                       SSE")
for k in range(6):
    r = y - model(t, *p); print(f"               {k:3d}   {np.round(p, 4)}   {r @ r:9.4f}")
    dp = np.linalg.lstsq(jac(p), r, rcond=None)[0]; p = p + dp
    if np.linalg.norm(dp) < 1e-10: break
r = y - model(t, *p); sigma2 = r @ r / (t.size - 3); cov = sigma2 * np.linalg.inv(jac(p).T @ jac(p)); se = np.sqrt(np.diag(cov))
print("final p =", p.round(4), " standard errors =", se.round(4), " (true A, tau, C = 5, 2.5, 1)")
popt, pcov = curve_fit(model, t, y, p0=[3, 1, 0]); print("scipy curve_fit:", popt.round(4), " matches Gauss-Newton:", np.allclose(popt, p, atol=1e-6))

# ผลของจุดเริ่มต้นที่แย่: อาจลู่เข้าสู่ minimum ท้องถิ่นหรือไม่ลู่เข้า
for p0 in ([3, 1, 0], [10, 20, 5], [0.1, 0.1, 0.1]):
    try:
        po, _ = curve_fit(model, t, y, p0=p0, maxfev=2000); sse = float(np.sum((y - model(t, *po))**2))
        print(f"start {p0}: stopped at {np.round(po, 3)}  SSE = {sse:.3f}  ->", "good fit" if sse < 1 else "bad solution")
    except Exception as e: print(f"start {p0}: failed ({type(e).__name__})")

# ทางลัด: แปลง log แล้วใช้ linear least squares  ln(y - C) = ln A - t/tau  (ต้องรู้ C) -> สัญญาณรบกวนไม่เท่ากันในโดเมน log
yy = y - C0; mask = yy > 0.05
c_log = np.polyfit(t[mask], np.log(yy[mask]), 1); print("log-linear fit (C known):  tau =", round(float(-1 / c_log[0]), 4), " A =", round(float(np.exp(c_log[1])), 4), " (used", int(mask.sum()), "of", t.size, "points)")
# เมื่อ noise เป็นแบบคูณ (multiplicative) การแปลง log ถูกต้อง; เมื่อเป็นแบบบวก มันให้ค่าเอียง (bias)
res = {"additive": [], "multiplicative": []}
for trial in range(200):
    rg = np.random.default_rng(100 + trial); clean = 5 * np.exp(-t / 2.5)
    for kind in res:
        noisy = clean + rg.normal(0, 0.1, t.size) if kind == "additive" else clean * np.exp(rg.normal(0, 0.1, t.size))
        m = noisy > 0.05; c2 = np.polyfit(t[m], np.log(noisy[m]), 1); res[kind].append(-1 / c2[0])
for kind in res: print(f"log-linear fit with {kind:14s} noise: mean tau = {np.mean(res[kind]):.3f} (true 2.5), std = {np.std(res[kind]):.3f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
tt = np.linspace(0, 10, 300); ax[0].plot(t, y, "ko", ms=4); ax[0].plot(tt, model(tt, *p), "r", label="Gauss-Newton fit"); ax[0].plot(tt, model(tt, A0, tau0, C0), "b:", label="true curve"); ax[0].legend(fontsize=8); ax[0].set_title("A exp(-t/tau) + C", fontsize=9); ax[0].grid(alpha=.3)
ax[1].hist(res["additive"], bins=25, alpha=.6, label="additive noise"); ax[1].hist(res["multiplicative"], bins=25, alpha=.6, label="multiplicative noise"); ax[1].axvline(2.5, color="k", ls="--")
ax[1].legend(fontsize=8); ax[1].set_xlabel("estimated tau from log-linear fit"); ax[1].set_title("log transform is biased unless noise is multiplicative", fontsize=9)
plt.tight_layout(); plt.show()
