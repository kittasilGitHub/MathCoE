import numpy as np
import matplotlib.pyplot as plt

th = np.linspace(0, 2 * np.pi, 1000)
curves = {
    "Circle  r = 2cos θ":        2 * np.cos(th),
    "Cardioid  r = 1 + cos θ":   1 + np.cos(th),
    "Rose  r = cos 3θ":          np.cos(3 * th),
    "Spiral  r = θ / 2π":        th / (2 * np.pi),
}
# แปลง (θ, r) -> (x, y) แล้ววาดบนแกนคาร์ทีเซียน (ใช้ได้แม้ r ติดลบ)
fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
for ax, (title, r) in zip(axs, curves.items()):
    x, y = r * np.cos(th), r * np.sin(th)
    for rr in (0.5, 1, 1.5, 2):                       # วงกลมอ้างอิงของรัศมี
        ax.add_patch(plt.Circle((0, 0), rr, fill=False, color="0.85"))
    ax.axhline(0, color="0.6", lw=.6); ax.axvline(0, color="0.6", lw=.6)
    ax.plot(x, y, lw=2); ax.set_aspect("equal"); ax.set_title(title, fontsize=10)
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2)
plt.tight_layout(); plt.show()

# พื้นที่ใต้กราฟเชิงขั้ว:  A = 1/2 ∫ r(θ)² dθ
# หัวใจ r = 1 + cos θ  ->  A = 3π/2
r = 1 + np.cos(th)
dth = th[1] - th[0]
area_num = 0.5 * np.sum(r[:-1]**2) * dth
print("cardioid area numeric =", round(area_num, 4), " exact 3π/2 =", round(1.5 * np.pi, 4))

# วงกลม r = 2cos θ คือวงกลมรัศมี 1 ที่จุดศูนย์กลาง (1, 0)  พื้นที่จริง = π
# ระวัง: เมื่อ θ วิ่งครบ 0..2π เส้นโค้งนี้ถูกวาดซ้ำ 2 รอบ จึงต้องรวมเฉพาะ θ ใน [-π/2, π/2]
r_full = 2 * np.cos(th)
print("circle area, θ in [0, 2π]     =", round(0.5 * np.sum(r_full[:-1]**2) * dth, 4), "(นับซ้ำ 2 เท่า)")
th1 = np.linspace(-np.pi / 2, np.pi / 2, 1000)
r1 = 2 * np.cos(th1)
print("circle area, θ in [-π/2, π/2] =", round(0.5 * np.sum(r1[:-1]**2) * (th1[1] - th1[0]), 4), " exact π =", round(np.pi, 4))

# เช็กว่าเป็นวงกลมศูนย์กลาง (1, 0) จริง: (x-1)² + y² = 1
x, y = r1 * np.cos(th1), r1 * np.sin(th1)
print("max |(x-1)²+y²-1| =", np.abs((x - 1)**2 + y**2 - 1).max().round(12))
