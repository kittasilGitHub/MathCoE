import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates

# ---- ข้อ 4: เพิ่ม hot spot ที่สามที่ (3.5, 1.0) กำลัง 20 แล้วหาพื้นที่ที่ T > 55 ----
n = 1000
X, Y = np.meshgrid(np.linspace(0, 5, n), np.linspace(0, 5, n))
def T3(x, y):
    return (40 + 30 * np.exp(-((x - 1.5)**2 + (y - 1.5)**2) / 1.0)
               + 25 * np.exp(-((x - 3.5)**2 + (y - 3.5)**2) / 1.5)
               + 20 * np.exp(-((x - 3.5)**2 + (y - 1.0)**2) / 1.0))
Z3 = T3(X, Y)
print("ข้อ 4: area(T>55) =", round((Z3 > 55).mean() * 25, 2), "mm²  =", round((Z3 > 55).mean() * 100, 1), "%   max T =", round(Z3.max(), 2))

# ---- ข้อ 5: gamma = 2 ทำให้ภาพมืดลงเท่าไร (ใช้ภาพเดียวกับ Lab 1.7) ----
N = 256
x, y = np.meshgrid(np.linspace(0, 1, N), np.linspace(0, 1, N))
I = np.clip(0.25 + 0.35 * x + 0.35 * (((x - 0.6)**2 + (y - 0.45)**2) < 0.04), 0, 1)
print("ข้อ 5: mean(I) =", I.mean().round(3), " mean(I**2) =", (I**2).mean().round(3))

# ---- ข้อ 7: หมุนภาพรอบจุดกึ่งกลางด้วยมุม θ (inverse mapping + interpolation) ----
def rotate_image(img, theta):
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    cy, cx = (h - 1) / 2, (w - 1) / 2
    # สำหรับแต่ละพิกเซลปลายทาง หมุนย้อนกลับเพื่อหาตำแหน่งต้นทาง แล้วอ่านค่าด้วย bilinear
    xs =  np.cos(theta) * (xx - cx) + np.sin(theta) * (yy - cy) + cx
    ys = -np.sin(theta) * (xx - cx) + np.cos(theta) * (yy - cy) + cy
    return map_coordinates(img, [ys, xs], order=1, cval=0.0)

R = rotate_image(I, np.radians(30))
print("ข้อ 7: shape =", R.shape, " rotate by 0° returns same image ?", np.allclose(rotate_image(I, 0.0), I))
fig, axs = plt.subplots(1, 2, figsize=(7, 3.4))
axs[0].imshow(I, cmap="gray", origin="lower", vmin=0, vmax=1); axs[0].set_title("original")
axs[1].imshow(R, cmap="gray", origin="lower", vmin=0, vmax=1); axs[1].set_title("rotated 30°")
plt.show()

# ---- ข้อ 8: ค่าสูงสุดของ sin x · cos y บน [0, 2π]² ----
u = np.linspace(0, 2 * np.pi, 1000)
U, V = np.meshgrid(u, u)
g = np.sin(U) * np.cos(V)
iy, ix = np.unravel_index(np.argmax(g), g.shape)
print("ข้อ 8: max =", g.max().round(4), " at x =", round(U[iy, ix], 3), " y =", round(V[iy, ix], 3), "(π/2 =", round(np.pi / 2, 3), ")")
