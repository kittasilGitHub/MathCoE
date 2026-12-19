import numpy as np
import matplotlib.pyplot as plt

# กรณีศึกษา: ระบบเวลาที่เก็บ 0.1 วินาทีเป็นเลขฐานสอง 23 บิตหลังจุด (ตัดทิ้ง ไม่ปัด)
frac_bits = 23
stored = np.floor(0.1 * 2**frac_bits) / 2**frac_bits
err_tick = 0.1 - stored
print(f"stored 0.1 = {stored:.12f}   error per tick = {err_tick:.3e} s")
for hours in (1, 8, 20, 48, 100):
    ticks = hours * 3600 * 10
    drift = ticks * err_tick
    print(f"after {hours:3d} h: clock drift = {drift:.4f} s   position error at 1676 m/s = {drift * 1676:7.1f} m")

# เทียบกับการนับเป็นจำนวนเต็ม (tick) แล้วค่อยแปลงเป็นวินาที: ไม่มีการสะสม
ticks = 100 * 3600 * 10
print("integer tick counter -> seconds:", ticks / 10, " (exact), drift = 0")

# float32 เก็บเวลาเป็นวินาที: ความละเอียดลดลงเมื่อเวลานานขึ้น
for t in (1.0, 3600.0, 86400.0, 7 * 86400.0, 100 * 86400.0):
    print(f"float32 time t = {t:10.0f} s : resolution = {np.spacing(np.float32(t)):.2e} s")
print("float32 t=1e6 s: adding 0.01 s changes the value?", np.float32(1e6) + np.float32(0.01) != np.float32(1e6))

# ความไวต่อข้อผิดพลาด (condition number ของปัญหา): rel err(out) ~ kappa * rel err(in), kappa = |x f'(x) / f(x)|
f = lambda x: np.log(x); df = lambda x: 1 / x
for x in (1.001, 1.1, 10.0):
    print(f"f=ln x at x={x:6.3f}: kappa = {abs(x * df(x) / f(x)):9.2f}   (input error 1e-10 -> output rel error ~ {abs(x * df(x) / f(x)) * 1e-10:.1e})")
# ตัวอย่างฟังก์ชัน sensitive : รากของพหุนาม Wilkinson ปรับสัมประสิทธิ์เพียง 1e-10
coef = np.poly(np.arange(1, 21)).astype(float)
r0 = np.sort(np.roots(coef).real)
coef2 = coef.copy(); coef2[1] *= (1 + 2**-30)
r1 = np.roots(coef2)
print("Wilkinson degree 20: roots 1..20 recovered max error =", f"{np.max(np.abs(r0 - np.arange(1, 21))):.1e}")
print("after perturbing x^19 coefficient by relative 2^-30 (~1e-9): max imag part =", f"{np.max(np.abs(r1.imag)):.2f}",
      " max |root shift| =", f"{np.max(np.abs(np.sort_complex(r1) - np.sort_complex(np.roots(coef)))):.2f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
hrs = np.linspace(0, 100, 200); ax[0].plot(hrs, hrs * 36000 * err_tick * 1676, color="crimson"); ax[0].set_xlabel("hours since power-on"); ax[0].set_ylabel("tracking error (m)")
ax[0].set_title("rounding error per tick accumulates linearly", fontsize=9); ax[0].grid(True, alpha=.3)
ax[1].plot(r0, np.zeros(20), "k.", label="original roots"); ax[1].plot(r1.real, r1.imag, "r.", label="perturbed coefficient")
ax[1].set_xlabel("Re"); ax[1].set_ylabel("Im"); ax[1].legend(fontsize=8); ax[1].set_title("Wilkinson polynomial: tiny input change, huge output change", fontsize=9)
plt.tight_layout(); plt.show()
