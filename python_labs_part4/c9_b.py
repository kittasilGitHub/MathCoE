import numpy as np
from math import factorial, e, pi, sin
import matplotlib.pyplot as plt

def errs(approx, true):
    ab = abs(approx - true); return ab, ab / abs(true)
ab, rel = errs(22 / 7, pi); print(f"22/7   abs = {ab:.3e}  rel = {rel:.3e}")
ab, rel = errs(355 / 113, pi); print(f"355/113 abs = {ab:.3e}  rel = {rel:.3e}")
print("significant digits ~ -log10(rel):", round(-np.log10(errs(22/7, pi)[1]), 1), "and", round(-np.log10(errs(355/113, pi)[1]), 1))

# Truncation error ของอนุกรมเทย์เลอร์ของ e และขอบเขตข้อผิดพลาดของเศษ
print("n  approx            abs err      remainder bound")
for n in (2, 4, 8, 12, 16):
    ap = sum(1 / factorial(k) for k in range(n)); bound = 3 / factorial(n)      # e^c/n!  with c<1
    print(f"{n:2d} {ap:.15f}  {abs(e - ap):.2e}   {bound:.2e}")

# sin(x) ด้วยเทย์เลอร์: x เล็กได้ผลดี x ใหญ่เกิด round-off (พจน์ใหญ่หักล้างกัน)
def sin_taylor(x, n):
    return sum((-1)**k * x**(2*k + 1) / factorial(2*k + 1) for k in range(n))
for x in (1.0, 10.0, 25.0):
    row = [abs(sin_taylor(x, n) - np.sin(x)) for n in (5, 10, 15, 20, 30, 40)]
    print(f"x={x:5.1f} abs err by n=5,10,15,20,30,40:", " ".join(f"{r:9.2e}" for r in row))
big = max(abs(25.0**(2*k + 1) / factorial(2*k + 1)) for k in range(40)); print("largest term for x=25 is", f"{big:.2e}", "-> round-off ~", f"{big * 2.2e-16:.1e}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ns = np.arange(1, 41)
for x in (1.0, 10.0, 25.0):
    ax[0].semilogy(ns, [abs(sin_taylor(x, n) - np.sin(x)) + 1e-18 for n in ns], "o-", ms=3, label=f"x={x:g}")
ax[0].axhline(2.2e-16, color="gray", ls=":"); ax[0].set_xlabel("number of terms"); ax[0].set_ylabel("|error|"); ax[0].legend(); ax[0].set_title("truncation falls, then round-off floor", fontsize=9)
ax[1].semilogy(range(1, 21), [abs(e - sum(1 / factorial(k) for k in range(n))) for n in range(1, 21)], "o-", label="actual")
ax[1].semilogy(range(1, 21), [3 / factorial(n) for n in range(1, 21)], "r--", label="bound 3/n!"); ax[1].legend(); ax[1].set_xlabel("terms n"); ax[1].set_title("Taylor remainder bound for e", fontsize=9)
plt.tight_layout(); plt.show()
