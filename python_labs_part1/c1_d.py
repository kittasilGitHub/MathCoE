import numpy as np
import matplotlib.pyplot as plt

# โดเมนของ f(x, y) = sqrt(4 - x² - y²) + ln(x)
# เงื่อนไข: 4 - x² - y² >= 0  และ  x > 0  ->  ครึ่งวงกลมรัศมี 2 ทางขวาของแกน y
X, Y = np.meshgrid(np.linspace(-3, 3, 600), np.linspace(-3, 3, 600))
in_domain = (4 - X**2 - Y**2 >= 0) & (X > 0)
area = in_domain.mean() * 36                      # พื้นที่ตาราง 6x6 = 36
print("approx area of domain =", round(area, 3), " exact = 2π =", round(2 * np.pi, 3))

plt.figure(figsize=(4.2, 4.2))
plt.imshow(in_domain, extent=[-3, 3, -3, 3], origin="lower", cmap="Blues")
plt.axhline(0, color="k", lw=.5); plt.axvline(0, color="k", lw=.5)
plt.title("Domain of √(4−x²−y²) + ln x"); plt.xlabel("x"); plt.ylabel("y")
plt.show()

# ลิมิตของฟังก์ชันหลายตัวแปรขึ้นกับ "เส้นทาง" ที่เข้าใกล้จุด (0, 0)
g = lambda x, y: x * y / (x**2 + y**2)            # ไม่มีลิมิตที่ (0, 0)
h = lambda x, y: x**2 * y / (x**2 + y**2)         # ลิมิต = 0
print("path y = m x      g(t, m t)      h(t, m t)     (t = 1e-4)")
t = 1e-4
for m in (0, 1, 2, -1):
    print(f"m = {m:>2}   {g(t, m*t):>12.6f} {h(t, m*t):>14.2e}")
