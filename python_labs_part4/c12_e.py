import numpy as np
from math import factorial, e
import matplotlib.pyplot as plt
from numpy.polynomial import Chebyshev, Legendre, Polynomial

# กรณีศึกษา: สร้างฟังก์ชัน exp บนไมโครคอนโทรลเลอร์ด้วยพหุนามดีกรีต่ำ บน [-1, 1]
t = np.linspace(-1, 1, 20001); f = np.exp
print("deg   Taylor max err   Chebyshev interp   Legendre L2 fit    Taylor bound e/(n+1)!")
rows = []
for n in (2, 3, 4, 5, 6, 8):
    taylor = Polynomial([1 / factorial(k) for k in range(n + 1)])
    cheb = Chebyshev.interpolate(f, n, domain=[-1, 1])
    leg = Legendre.fit(t, f(t), n)                                    # least squares ด้วยฐาน Legendre (ตั้งฉาก)
    errs = [np.max(np.abs(p(t) - f(t))) for p in (taylor, cheb, leg)]; rows.append(errs)
    print(f"{n:3d}   {errs[0]:14.2e}   {errs[1]:16.2e}   {errs[2]:15.2e}    {e / factorial(n + 1):12.2e}")
print("Taylor error / Chebyshev error at degrees 2,3,4,5,6,8:", [round(float(r[0] / r[1]), 1) for r in rows])

# ตัวอย่าง sin x บน [-pi/4, pi/4] ด้วยพหุนามคี่ x(a1 + a3 x^2 + a5 x^4) ดีกรี 5 ใช้ 3 สัมประสิทธิ์
x = np.linspace(-np.pi / 4, np.pi / 4, 20001)
tay = np.array([1, -1/6, 1/120])
B_ = np.column_stack([x, x**3, x**5]); ls = np.linalg.lstsq(B_, np.sin(x), rcond=None)[0]
def horner_odd(c, x): return x * (c[0] + x * x * (c[1] + x * x * c[2]))
print("sin on [-pi/4, pi/4], odd degree 5 (3 coefficients, Horner: 3 mult + 2 add + 1 mult):")
print("  Taylor coefficients   :", tay.round(6), " max err =", f"{np.max(np.abs(horner_odd(tay, x) - np.sin(x))):.2e}")
print("  least-squares fit     :", ls.round(6), " max err =", f"{np.max(np.abs(horner_odd(ls, x) - np.sin(x))):.2e}")
w = (x / (np.pi / 4)); wgt = (1 - np.clip(w, -0.9999, 0.9999)**2) ** -0.25        # น้ำหนัก Chebyshev 1/sqrt(1-w^2) (ใส่เป็นรากที่สองในแถวของ LS) ลดข้อผิดพลาดสูงสุดใกล้ปลาย
ls_w = np.linalg.lstsq(B_ * wgt[:, None], np.sin(x) * wgt, rcond=None)[0]
print("  Chebyshev-weighted LS :", ls_w.round(6), " max err =", f"{np.max(np.abs(horner_odd(ls_w, x) - np.sin(x))):.2e}")
x32 = x.astype(np.float32); c32 = ls.astype(np.float32); y32 = x32 * (c32[0] + x32 * x32 * (c32[1] + x32 * x32 * c32[2]))
print("  float32 evaluation of the LS fit: max err =", f"{np.max(np.abs(y32.astype(float) - np.sin(x))):.2e}", "(approximation error dominates; float32 eps = 1.2e-7)")

# อนุกรมฟูริเยร์ = least squares ด้วยฐาน sin, cos : คลื่นสี่เหลี่ยม และ Gibbs phenomenon
tt = np.linspace(-np.pi, np.pi, 20001, endpoint=False); sq = np.sign(tt)
def fourier(N): return sum((4 / (np.pi * k)) * np.sin(k * tt) for k in range(1, N + 1, 2))
print("square wave Fourier fit:   N  L2 error   max overshoot above 1")
for N in (5, 15, 51, 201): print(f"                          {N:3d}  {np.sqrt(np.mean((fourier(N) - sq)**2)):.4f}   {fourier(N).max() - 1:.4f}")
print("Gibbs limit: overshoot -> 0.1790 = 8.95% of the total jump (2) and does not go to 0 as N grows")

fig, ax = plt.subplots(1, 3, figsize=(12, 3.7))
ns = (2, 3, 4, 5, 6, 8); ax[0].semilogy(ns, [r[0] for r in rows], "o-", label="Taylor"); ax[0].semilogy(ns, [r[1] for r in rows], "s-", label="Chebyshev interpolation"); ax[0].semilogy(ns, [r[2] for r in rows], "^-", label="Legendre least squares")
ax[0].set_xlabel("degree"); ax[0].set_ylabel("max error on [-1, 1]"); ax[0].legend(fontsize=7); ax[0].grid(True, which="both", alpha=.3); ax[0].set_title("approximating exp(x)", fontsize=9)
ax[1].plot(x, horner_odd(tay, x) - np.sin(x), label="Taylor"); ax[1].plot(x, horner_odd(ls, x) - np.sin(x), label="least squares"); ax[1].plot(x, horner_odd(ls_w, x) - np.sin(x), label="Chebyshev-weighted"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3); ax[1].set_title("error of sin approximations (degree 5)", fontsize=9)
ax[2].plot(tt, sq, "k", lw=1); ax[2].plot(tt, fourier(15), label="N = 15"); ax[2].plot(tt, fourier(51), label="N = 51"); ax[2].set_xlim(-0.5, 1.5); ax[2].legend(fontsize=8); ax[2].set_title("Gibbs overshoot does not shrink", fontsize=9); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.show()
