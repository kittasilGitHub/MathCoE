import numpy as np
import matplotlib.pyplot as plt

# เมทริกซ์ 2x2 เลื่อนตำแหน่งไม่ได้ (ศูนย์ต้องอยู่กับที่) -> ใช้พิกัด homogeneous (x, y, 1) กับเมทริกซ์ 3x3
def Tr(tx, ty): return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1.]])
def Rot(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def Sc(sx, sy): return np.diag([sx, sy, 1.])

# สไปรต์ลูกศร (จุดยอดเป็นคอลัมน์ แถวที่สามเป็น 1)
ship = np.array([[0, 3, 0, 1, 0], [-1, 0, 1, 0, -1], [1, 1, 1, 1, 1]], float)

# หมุน 90° รอบจุดหมุน (4, 1) : เลื่อนจุดหมุนมาที่จุดกำเนิด, หมุน, แล้วเลื่อนกลับ
pivot = (4, 1)
M = Tr(*pivot) @ Rot(90) @ Tr(-pivot[0], -pivot[1])
print("M =\n", M.round(3))
print("pivot stays fixed:", (M @ np.array([4, 1, 1.])).round(6))
print("point (6, 1) -> ", (M @ np.array([6, 1, 1.])).round(6), "(expected (4, 3))")

# ลำดับการแปลง: ย่อ -> หมุนรอบจุดหมุน -> เลื่อนไปที่ฉาก
Mall = Tr(8, 2) @ M @ Sc(0.8, 0.8)
placed = Mall @ ship
print("one matrix for 3 steps; det of top-left 2x2 =", round(np.linalg.det(Mall[:2, :2]), 3), "(= 0.8^2)")

# 1000 สไปรต์ในเฟรมเดียว: จุดยอดทั้งหมดเป็นเมทริกซ์ 3 x (5 x 1000)
rng = np.random.default_rng(0)
many = np.hstack([Tr(*rng.uniform(0, 100, 2)) @ ship for _ in range(1000)])
out = Mall @ many
print("1000 sprites:", many.shape, "->", out.shape, "in one matrix product")

fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.plot(*ship[:2], "C0-o", label="original"); ax.plot(*(M @ ship)[:2], "C1-o", label="rotate 90° about pivot")
ax.plot(*placed[:2], "C2-o", label="scale 0.8, rotate, translate")
ax.plot(*pivot, "r*", ms=12, label="pivot (4, 1)"); ax.set_aspect("equal"); ax.grid(True); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()
