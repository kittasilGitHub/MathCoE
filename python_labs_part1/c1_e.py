import numpy as np
import matplotlib.pyplot as plt

# ภาพขาวดำ = ฟังก์ชัน I(x, y) -> [0, 1]  (0 = ดำ, 1 = ขาว)
N = 256
x, y = np.meshgrid(np.linspace(0, 1, N), np.linspace(0, 1, N))
I = 0.25 + 0.35 * x                                       # ไล่เฉดซ้ายไปขวา
I += 0.35 * (((x - 0.6)**2 + (y - 0.45)**2) < 0.04)       # วงกลมสว่าง
I = np.clip(I, 0, 1)
print("shape =", I.shape, " min =", I.min().round(3), " max =", I.max().round(3), " mean =", I.mean().round(3))

# การแก้ภาพคือการประกอบฟังก์ชัน  g(I(x, y))
bright   = np.clip(I + 0.25, 0, 1)                        # เพิ่มความสว่าง
contrast = np.clip(1.8 * (I - 0.5) + 0.5, 0, 1)           # เพิ่มคอนทราสต์รอบค่ากลาง 0.5
gamma    = I ** 0.5                                       # gamma < 1 ทำให้ส่วนมืดสว่างขึ้น
negative = 1 - I
for name, img in [("original", I), ("bright", bright), ("contrast", contrast), ("gamma", gamma), ("negative", negative)]:
    print(f"{name:9s} mean = {img.mean():.3f}   std = {img.std():.3f}")

fig, axs = plt.subplots(1, 5, figsize=(14, 3.2))
for ax, (t, img) in zip(axs, [("I", I), ("I + 0.25", bright), ("1.8(I−0.5)+0.5", contrast), ("I^0.5", gamma), ("1 − I", negative)]):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, origin="lower"); ax.set_title(t); ax.axis("off")
plt.tight_layout(); plt.show()

# ภาพตัดตามแนวนอน: ค่าของ I ตามแถว y = 0.45 (แถวกลางของวงกลม) -> ฟังก์ชันตัวแปรเดียว
row = int(0.45 * (N - 1))
plt.figure(figsize=(7, 2.8))
plt.plot(np.linspace(0, 1, N), I[row], label="I")
plt.plot(np.linspace(0, 1, N), gamma[row], "--", label="I^0.5")
plt.xlabel("x"); plt.ylabel("value"); plt.legend(); plt.title("Horizontal profile at y = 0.45")
plt.show()

# I[แถว, คอลัมน์] = I[y, x]  ดัชนีแรกคือ y เสมอ
print("I[row=0, col=255] =", I[0, 255].round(3), "   I[row=255, col=0] =", I[255, 0].round(3))
