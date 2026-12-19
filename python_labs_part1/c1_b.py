import numpy as np
import matplotlib.pyplot as plt

X, Y = np.meshgrid(np.linspace(-3, 3, 300), np.linspace(-3, 3, 300))
funcs = {
    "f = x² + y²  (bowl)":        X**2 + Y**2,
    "f = x² − y²  (saddle)":      X**2 - Y**2,
    "f = x·y":                    X * Y,
    "f = 2x + y  (plane)":        2 * X + Y,
}
fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
for ax, (title, Z) in zip(axs, funcs.items()):
    cs = ax.contour(X, Y, Z, levels=11, cmap="coolwarm")
    ax.clabel(cs, fontsize=6)
    ax.set_aspect("equal"); ax.set_title(title, fontsize=10)
    ax.set_xlabel("x"); ax.set_ylabel("y")
plt.tight_layout(); plt.show()

# Slice: ตัดผิว f(x, y) ด้วยระนาบ y = 1 จะได้ฟังก์ชันตัวแปรเดียว g(x) = f(x, 1)
x = np.linspace(-3, 3, 7)
print("x       :", x)
print("x²+1    :", x**2 + 1)           # f = x² + y² ที่ y = 1
print("x²−1    :", x**2 - 1)           # f = x² − y² ที่ y = 1
