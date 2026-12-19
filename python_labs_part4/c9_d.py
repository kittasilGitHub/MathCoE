import numpy as np
import matplotlib.pyplot as plt

eps = np.finfo(float).eps
f, df = np.sin, np.cos; x0 = 1.0
hs = 10.0 ** -np.arange(1, 17, 0.5)
fwd = np.array([abs((f(x0 + h) - f(x0)) / h - df(x0)) for h in hs])
cen = np.array([abs((f(x0 + h) - f(x0 - h)) / (2*h) - df(x0)) for h in hs])
i1, i2 = np.argmin(fwd), np.argmin(cen)
print(f"forward : best h = {hs[i1]:.1e}  min error = {fwd[i1]:.1e}   theory h ~ sqrt(eps) = {np.sqrt(eps):.1e}")
print(f"central : best h = {hs[i2]:.1e}  min error = {cen[i2]:.1e}   theory h ~ eps^(1/3) = {eps**(1/3):.1e}")
print("h        forward err   central err")
for h in (1e-1, 1e-3, 1e-5, 1e-8, 1e-11, 1e-14):
    print(f"{h:6.0e}   {abs((f(x0 + h) - f(x0)) / h - df(x0)):.2e}    {abs((f(x0 + h) - f(x0 - h)) / (2*h) - df(x0)):.2e}")
# ลำดับความแม่นยำ: forward O(h), central O(h^2) -> ลด h 10 เท่า error ลด 10 และ 100 เท่า
r1 = fwd[np.where(np.isclose(hs, 1e-2))[0][0]] / fwd[np.where(np.isclose(hs, 1e-3))[0][0]]
r2 = cen[np.where(np.isclose(hs, 1e-2))[0][0]] / cen[np.where(np.isclose(hs, 1e-3))[0][0]]
print(f"h: 1e-2 -> 1e-3 : forward error ratio = {r1:.1f}, central error ratio = {r2:.1f}")

# สอง round-off ที่ซ่อนอยู่: สร้างค่า x+h ให้เป็นตัวเลขที่แทนได้พอดีช่วยได้
h = 1e-8; xh = x0 + h; hh = xh - x0
print("h =", h, " actual step after rounding x+h =", hh, " relative change =", abs(hh - h) / h)

# Complex-step derivative: f'(x) ~ Im f(x + ih) / h  ไม่มีการลบกัน จึงใช้ h เล็กมากได้
for h in (1e-8, 1e-20, 1e-100):
    print(f"complex step h={h:7.0e}: error = {abs(np.imag(np.sin(x0 + 1j*h)) / h - np.cos(x0)):.2e}")

# Richardson extrapolation: รวม central ที่ h และ h/2 ลบพจน์ h^2
def rich(h): D = lambda s: (f(x0 + s) - f(x0 - s)) / (2*s); return (4*D(h/2) - D(h)) / 3
print("Richardson h=0.1 error =", f"{abs(rich(0.1) - df(x0)):.1e}", " vs central h=0.1 error =", f"{abs((f(x0+0.1)-f(x0-0.1))/0.2 - df(x0)):.1e}")

fig, ax = plt.subplots(1, 1, figsize=(9, 4))
ax.loglog(hs, fwd + 1e-18, "o-", ms=3, label="forward  (f(x+h)-f(x))/h"); ax.loglog(hs, cen + 1e-18, "s-", ms=3, label="central  (f(x+h)-f(x-h))/2h")
ax.axvline(np.sqrt(eps), color="C0", ls=":"); ax.axvline(eps**(1/3), color="C1", ls=":")
ax.set_xlabel("step size h"); ax.set_ylabel("|error| of derivative of sin at x=1"); ax.legend(fontsize=8); ax.grid(True, which="both", alpha=.3)
ax.set_title("U-shaped error: truncation (left of the dip) vs round-off", fontsize=9)
plt.tight_layout(); plt.show()
