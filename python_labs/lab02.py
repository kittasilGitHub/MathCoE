import numpy as np, cmath
import matplotlib.pyplot as plt

# พิกัดเชิงขั้ว <-> คาร์ทีเซียน
x, y = 3.0, 4.0
r, theta = np.hypot(x, y), np.arctan2(y, x)
print(f"r={r:.2f}, theta={np.degrees(theta):.2f} deg")   # 5.00, 53.13
print(r * np.cos(theta), r * np.sin(theta))               # กลับได้ 3, 4

# จำนวนเชิงซ้อน: รวมสัญญาณ 3cos(wt) + 4cos(wt + 90°)
z = 3 * cmath.exp(0j) + 4 * cmath.exp(1j * np.pi / 2)
print("amplitude =", round(abs(z), 3), " phase =", round(np.degrees(cmath.phase(z)), 2))  # 5.0, 53.13

# ตรวจสอบด้วยการจำลอง
wt = np.linspace(0, 2 * np.pi, 1000)
s = 3 * np.cos(wt) + 4 * np.cos(wt + np.pi / 2)
print("max of sum =", round(s.max(), 3))                  # ~5.0

# รากที่ N ของ 1 (พื้นฐานของ DFT/FFT)
N = 8
roots = np.exp(2j * np.pi * np.arange(N) / N)
print("sum of roots =", round(abs(roots.sum()), 10))      # 0
plt.scatter(roots.real, roots.imag); plt.gca().set_aspect("equal")
th = np.linspace(0, 2*np.pi, 200); plt.plot(np.cos(th), np.sin(th), alpha=.3); plt.show()

# รูปทรงเรขาคณิต: วงกลมชนกัน (collision) ในเกม
def collide(c1, r1, c2, r2):
    return np.hypot(c1[0] - c2[0], c1[1] - c2[1]) <= r1 + r2
print(collide((0, 0), 1, (1.5, 0), 1), collide((0, 0), 1, (3, 0), 1))   # True False
