import numpy as np
import matplotlib.pyplot as plt

# cross product: ผลลัพธ์ตั้งฉากกับเวกเตอร์ทั้งสอง ขนาด = พื้นที่สี่เหลี่ยมด้านขนาน
P = np.array([1., 0, 0]); Q = np.array([0., 2, 0]); R = np.array([0., 0, 3])
n = np.cross(Q - P, R - P)
print("normal n =", n, " |n| =", np.linalg.norm(n))
print("triangle area =", 0.5 * np.linalg.norm(n))
print("n . (Q-P), n . (R-P) =", n @ (Q - P), n @ (R - P))   # ต้องเป็น 0
print("plane: %gx + %gy + %gz = %g" % (*n, n @ P))
print("distance origin->plane =", round(abs(n @ P) / np.linalg.norm(n), 4))
print("a x b = -(b x a):", np.cross([1, 0, 0], [0, 1, 0]), np.cross([0, 1, 0], [1, 0, 0]))

# กรณีศึกษา: การให้แสงแบบ Lambert  ความสว่าง = max(0, n . L)
N = 200
x, y = np.meshgrid(np.linspace(-1, 1, N), np.linspace(-1, 1, N))
inside = x**2 + y**2 <= 1
z = np.sqrt(np.clip(1 - x**2 - y**2, 0, None))   # ผิวทรงกลมหนึ่งหน่วย
normal = np.stack([x, y, z], axis=-1)              # เวกเตอร์ตั้งฉากผิวที่แต่ละจุด = ตำแหน่ง
fig, ax = plt.subplots(1, 3, figsize=(10, 3.4))
for a, L in zip(ax, ([0, 0, 1.], [1, 1, 1.], [-1, 0.3, 0.4])):
    L = np.array(L) / np.linalg.norm(L)
    I = np.clip(normal @ L, 0, None)
    I[~inside] = np.nan
    a.imshow(I, origin="lower", cmap="gray", vmin=0, vmax=1)
    a.set_title("light = " + str(np.round(L, 2))); a.axis("off")
    print("light", np.round(L, 2), "mean brightness on sphere =", round(np.nanmean(I), 4))
plt.tight_layout(); plt.show()
# จุด (0.6, 0, 0.8) กับแสงจากด้านบน (0,0,1): ความสว่าง = 0.8
print("brightness at (0.6,0,0.8):", np.array([0.6, 0, 0.8]) @ np.array([0, 0, 1.]))
