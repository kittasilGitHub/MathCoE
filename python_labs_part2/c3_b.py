import numpy as np
import matplotlib.pyplot as plt

# มุมระหว่างเวกเตอร์สองตัวจาก dot product
a = np.array([1., 2., 2.]); b = np.array([2., 1., 2.])
cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
print("cos =", round(cos, 4), " = 8/9 =", round(8 / 9, 4))
print("angle (deg) =", round(np.degrees(np.arccos(cos)), 2))

# งาน W = F . d : แรง F = (10, 5) N เลื่อนวัตถุ d = (4, 0) m
F = np.array([10., 5.]); d = np.array([4., 0.])
print("work W =", F @ d, "J")

# การโปรเจกต์ u ลงบน v  แล้วตรวจว่าส่วนที่เหลือตั้งฉากกับ v
u = np.array([3., 4.]); v = np.array([5., 1.])
proj = (u @ v) / (v @ v) * v
res = u - proj
print("proj =", proj.round(4), " residual =", res.round(4))
print("residual . v =", round(res @ v, 12))
print("|u|^2 =", u @ u, " |proj|^2 + |res|^2 =", round(proj @ proj + res @ res, 6))

fig, ax = plt.subplots(figsize=(5.2, 4))
def arrow(vec, c, lab, start=(0, 0), ls="-"):
    ax.annotate("", xy=np.add(start, vec), xytext=start,
                arrowprops=dict(arrowstyle="->", color=c, lw=2, ls=ls))
    ax.text(*(np.add(start, vec) + 0.1), lab, color=c)
arrow(u, "C0", "u"); arrow(v, "C1", "v")
arrow(proj, "C2", "proj")
arrow(res, "C3", "u - proj", start=proj, ls="--")
ax.set_xlim(-0.5, 6); ax.set_ylim(-0.5, 4.8); ax.set_aspect("equal"); ax.grid(True)
ax.set_title("projection of u onto v")
plt.tight_layout(); plt.show()
