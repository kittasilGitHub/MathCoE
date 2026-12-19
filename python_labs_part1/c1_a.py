import numpy as np
import matplotlib.pyplot as plt

# อุณหภูมิบนชิป T(x, y) มี hot spot ที่ (2, 3)  หน่วย: x, y เป็น mm, T เป็น °C
def T(x, y):
    return 40 + 30 * np.exp(-((x - 2)**2 + (y - 3)**2) / 2)

print("T(2,3) =", T(2, 3))                 # จุดร้อนที่สุด
print("T(0,0) =", round(T(0, 0), 2))       # มุมชิป
print("T(5,5) =", round(T(5, 5), 2))

# meshgrid: สร้างตารางจุดแล้วให้ฟังก์ชันทำงานพร้อมกันทั้งตาราง
x = np.linspace(0, 5, 200)
y = np.linspace(0, 5, 200)
X, Y = np.meshgrid(x, y)
Z = T(X, Y)
print("shape of X, Y, Z:", X.shape, Y.shape, Z.shape)

fig = plt.figure(figsize=(10, 4.2))
ax1 = fig.add_subplot(1, 2, 1, projection="3d")
ax1.plot_surface(X, Y, Z, cmap="inferno", linewidth=0)
ax1.set_xlabel("x (mm)"); ax1.set_ylabel("y (mm)"); ax1.set_zlabel("T (°C)")
ax1.set_title("Surface z = T(x, y)")

ax2 = fig.add_subplot(1, 2, 2)
cs = ax2.contourf(X, Y, Z, 20, cmap="inferno")
ax2.contour(X, Y, Z, levels=[55], colors="cyan", linewidths=2)   # level curve T = 55
fig.colorbar(cs, ax=ax2, label="°C")
ax2.set_aspect("equal"); ax2.set_xlabel("x (mm)"); ax2.set_ylabel("y (mm)")
ax2.set_title("Contour plot, cyan = level curve T = 55")
plt.tight_layout(); plt.show()
