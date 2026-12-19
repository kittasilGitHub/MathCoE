import numpy as np
import cmath

# ข้อ 2: (6, -30°) -> Cartesian
r, th = 6, np.radians(-30)
print("ข้อ 2:", np.round([r * np.cos(th), r * np.sin(th)], 4))

# ข้อ 3: ระยะจาก (1, 2) ถึงเส้น 3x + 4y - 10 = 0
a, b, c, p = 3, 4, -10, (1, 2)
print("ข้อ 3:", abs(a * p[0] + b * p[1] + c) / np.hypot(a, b))

# ข้อ 5: RLC R = 100 Ω, L = 20 mH, C = 20 µF, f = 1 kHz, v = 10 cos(ωt) V
R, L, C, V, f = 100.0, 20e-3, 20e-6, 10.0, 1000.0
w = 2 * np.pi * f
Z = R + 1j * (w * L - 1 / (w * C))
I = V / Z
print(f"ข้อ 5: Z = {Z.real:.2f} + j{Z.imag:.2f} Ω, |Z| = {abs(Z):.2f} Ω, arg = {np.degrees(cmath.phase(Z)):.2f}°")
print(f"       I = {abs(I)*1000:.2f} mA ∠ {np.degrees(cmath.phase(I)):.2f}°,  f_r = {1/(2*np.pi*np.sqrt(L*C)):.1f} Hz")

# ข้อ 6: พื้นที่ของ r = 2 + 2 cos θ  (= 1/2 ∫ r² dθ)
th = np.linspace(0, 2 * np.pi, 100001)
rr = 2 + 2 * np.cos(th)
print("ข้อ 6: area =", round(0.5 * np.sum(rr[:-1]**2) * (th[1] - th[0]), 4), " exact 6π =", round(6 * np.pi, 4))

# ข้อ 7: โทน 50.5 Hz ไม่ตรงกับ bin ของ DFT -> พลังงานรั่วไปหลาย bin (spectral leakage)
fs, M = 1000, 1000
t = np.arange(M) / fs
X = np.fft.fft(np.cos(2 * np.pi * 50.5 * t))
amp = 2 * np.abs(X[:M // 2]) / M
top = np.argsort(amp)[-3:][::-1]
print("ข้อ 7: top bins:", [(int(k), round(float(amp[k]), 3)) for k in top], " (โทนจริงแอมพลิจูด 1.0)")

# ข้อ 8: จุดอยู่ในรูปหลายเหลี่ยมหรือไม่ (ray casting: นับจำนวนครั้งที่รังสีไปทางขวาตัดขอบ)
def point_in_polygon(pt, poly):
    x, y = pt; inside = False
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):                         # ขอบคร่อมแนวนอนที่ y
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x_cross > x:
                inside = not inside
    return inside
poly = [(0, 0), (4, 0), (5, 2), (2, 4), (0, 3)]
print("ข้อ 8:", [point_in_polygon(p, poly) for p in [(2, 2), (5, 4), (0.5, 0.5), (4.9, 0.5), (-1, 1)]])
