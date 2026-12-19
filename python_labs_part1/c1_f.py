import numpy as np
import matplotlib.pyplot as plt

# กรณีศึกษา: ชิป 5x5 mm ที่มี hot spot สองจุด (CPU core ที่ (1.5, 1.5) และ GPU block ที่ (3.5, 3.5))
def T(x, y, gpu=1.0):
    hot1 = 30 * np.exp(-((x - 1.5)**2 + (y - 1.5)**2) / 1.0)
    hot2 = gpu * 25 * np.exp(-((x - 3.5)**2 + (y - 3.5)**2) / 1.5)
    return 40 + hot1 + hot2

n = 1000
X, Y = np.meshgrid(np.linspace(0, 5, n), np.linspace(0, 5, n))
Z = T(X, Y)

# 1) อุณหภูมิสูงสุดอยู่ที่ไหน (ดัชนีแรกของ argmax คือแถว = y)
iy, ix = np.unravel_index(np.argmax(Z), Z.shape)
print(f"max T = {Z.max():.2f} °C at x = {X[iy, ix]:.2f} mm, y = {Y[iy, ix]:.2f} mm")

# 2) พื้นที่ที่ร้อนเกินเกณฑ์: ค่าเฉลี่ยของมาสก์ boolean = สัดส่วนพื้นที่
print("threshold  area(mm²)  percent of chip")
for thr in (50, 55, 60, 65):
    frac = (Z > thr).mean()
    print(f"{thr:>5} °C  {frac*25:>9.2f}  {frac*100:>10.1f} %")

# 3) ตรวจกับสูตร: hot spot เดี่ยว T = 55 คือวงกลมรัศมี sqrt(2 ln 2) mm
Z1 = 40 + 30 * np.exp(-((X - 2)**2 + (Y - 3)**2) / 2)
print("single hot spot  area =", round((Z1 > 55).mean() * 25, 3), " exact π·2ln2 =", round(np.pi * 2 * np.log(2), 3))

# 4) ลดกำลังของ GPU block เหลือ 60% พื้นที่ที่เกิน 55 °C เปลี่ยนไปเท่าไร
Z_cool = T(X, Y, gpu=0.6)
print("hot area (T>55) before =", round((Z > 55).mean() * 25, 2), " after =", round((Z_cool > 55).mean() * 25, 2), "mm²")
print("max T after cooling    =", round(Z_cool.max(), 2), "°C")

fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, data, title in zip(axs, (Z, Z_cool), ("Before", "GPU power × 0.6")):
    cs = ax.contourf(X, Y, data, 20, cmap="inferno", vmin=40, vmax=70)
    ax.contour(X, Y, data, levels=[55], colors="cyan", linewidths=2)
    ax.set_aspect("equal"); ax.set_title(title + "  (cyan: T = 55 °C)")
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
fig.colorbar(cs, ax=axs, label="°C", shrink=0.8)
plt.show()
