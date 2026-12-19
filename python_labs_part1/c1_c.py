import numpy as np
import matplotlib.pyplot as plt

# (1) ฟังก์ชันค่าเวกเตอร์ของตัวแปรเดียว  r(t): R -> R^3  (เส้นทางเกลียว)
t = np.linspace(0, 4 * np.pi, 401)
r = np.array([np.cos(t), np.sin(t), t / 5])
print("r shape:", r.shape)                 # (3, 401): 3 พิกัด x 401 จุดเวลา
print("r(0)    =", r[:, 0].round(3))
print("r(2π)   =", r[:, 200].round(3))

# (2) ฟังก์ชันค่าเวกเตอร์ของสองตัวแปร  F(x, y): R^2 -> R^2  (สนามการหมุน)
def F(x, y):
    return np.array([-y, x])               # เวกเตอร์ตั้งฉากกับตำแหน่ง
print("F(2, 3) =", F(2, 3))                # [-3, 2]

X, Y = np.meshgrid(np.linspace(-2, 2, 15), np.linspace(-2, 2, 15))
U, V = F(X, Y)
speed = np.hypot(U, V)

fig = plt.figure(figsize=(10, 4.2))
ax1 = fig.add_subplot(1, 2, 1, projection="3d")
ax1.plot(*r, lw=2); ax1.set_title("Path r(t) = (cos t, sin t, t/5)")
ax1.set_xlabel("x"); ax1.set_ylabel("y"); ax1.set_zlabel("z")
ax2 = fig.add_subplot(1, 2, 2)
q = ax2.quiver(X, Y, U, V, speed, cmap="viridis")
fig.colorbar(q, ax=ax2, label="|F|"); ax2.set_aspect("equal")
ax2.set_title("Vector field F(x, y) = (−y, x)")
plt.tight_layout(); plt.show()

# F แมปจุดไปเวกเตอร์: ขนาดเท่ากับระยะจากจุดกำเนิด และทิศตั้งฉากกับตำแหน่ง
p = np.array([2.0, 3.0]); v = F(*p)
print("|F| =", np.linalg.norm(v).round(4), " |p| =", np.linalg.norm(p).round(4), " p·F =", p @ v)
