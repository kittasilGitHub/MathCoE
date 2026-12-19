import numpy as np
import matplotlib.pyplot as plt

# ฟังก์ชันค่าจริงหลายตัวแปร: อุณหภูมิบนชิป T(x, y) มี hot spot ที่ (2, 3)
def T(x, y):
    return 40 + 30 * np.exp(-((x - 2)**2 + (y - 3)**2) / 2)

print("T(2,3) =", T(2, 3))          # 70.0
print("T(0,0) =", round(T(0, 0), 2))

X, Y = np.meshgrid(np.linspace(0, 5, 200), np.linspace(0, 5, 200))
cs = plt.contourf(X, Y, T(X, Y), 20, cmap="inferno")
plt.contour(X, Y, T(X, Y), levels=[55], colors="cyan")   # level curve T = 55
plt.colorbar(cs, label="°C"); plt.xlabel("x (mm)"); plt.ylabel("y (mm)")
plt.title("Level curves of T(x, y)"); plt.show()

# ฟังก์ชันค่าเวกเตอร์ R^2 -> R^2 : F(x, y) = (x + y, x*y)
def F(x, y):
    return np.array([x + y, x * y])
print("F(2, 3) =", F(2, 3))         # [5 6]

# เส้นทางในปริภูมิ r(t) : R -> R^3  (เกลียว)
t = np.linspace(0, 4 * np.pi, 400)
r = np.array([np.cos(t), np.sin(t), t / 5])
print("r shape:", r.shape)          # (3, 400)
