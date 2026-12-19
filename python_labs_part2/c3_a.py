import numpy as np
import matplotlib.pyplot as plt

# เวกเตอร์ = อาเรย์ 1 มิติ: บวก ลบ คูณสเกลาร์ ทำทีละองค์ประกอบ
a = np.array([2., 1.]); b = np.array([1., 3.])
print("a + b  =", a + b)
print("2a - b =", 2 * a - b)

# นอร์ม L1, L2, L-infinity ของเวกเตอร์เดียวกัน
v = np.array([3., -4., 12.])
for p in (1, 2, np.inf):
    print(f"L{p} norm of v =", np.linalg.norm(v, p))
u = v / np.linalg.norm(v)                    # เวกเตอร์หนึ่งหน่วยทิศเดียวกับ v
print("unit u =", u.round(4), "  |u| =", np.linalg.norm(u))

# รูปที่ 1: ผลบวกแบบสี่เหลี่ยมด้านขนาน   รูปที่ 2: "วงกลมหนึ่งหน่วย" ของแต่ละนอร์ม
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for vec, c, lab in ((a, "C0", "a"), (b, "C1", "b"), (a + b, "C3", "a+b")):
    ax[0].annotate("", xy=vec, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=c, lw=2))
    ax[0].text(*(vec * 1.04), lab, color=c)
ax[0].plot([a[0], a[0] + b[0]], [a[1], a[1] + b[1]], "k:")
ax[0].plot([b[0], a[0] + b[0]], [b[1], a[1] + b[1]], "k:")
ax[0].set_xlim(-0.5, 4); ax[0].set_ylim(-0.5, 4.6); ax[0].set_aspect("equal")
ax[0].grid(True); ax[0].set_title("vector addition")

t = np.linspace(0, 2 * np.pi, 400)
d = np.vstack([np.cos(t), np.sin(t)])         # ทิศทางต่างๆ
for p, c in ((1, "C1"), (2, "C0"), (np.inf, "C2")):
    r = 1 / np.linalg.norm(d, p, axis=0)      # ยืด/หดแต่ละทิศให้ได้นอร์ม p เท่ากับ 1
    ax[1].plot(r * d[0], r * d[1], c, label=f"p = {p}")
ax[1].set_aspect("equal"); ax[1].grid(True); ax[1].legend()
ax[1].set_title("unit balls: ||x||_p = 1")
plt.tight_layout(); plt.show()
