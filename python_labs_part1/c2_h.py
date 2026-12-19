import numpy as np
import matplotlib.pyplot as plt

# ---------- เส้นตรง: ระยะจากจุดถึงเส้น ----------
def dist_point_line(p, a, b):
    """ระยะจากจุด p ถึงเส้นตรงที่ผ่านจุด a, b  (ใช้ cross product ในระนาบ)"""
    p, a, b = map(np.asarray, (p, a, b))
    ab, ap = b - a, p - a
    return abs(ab[0] * ap[1] - ab[1] * ap[0]) / np.linalg.norm(ab)
print("dist((4,1), line (0,0)-(3,4)) =", dist_point_line((4, 1), (0, 0), (3, 4)))   # |3·1 − 4·4|/5 = 13/5

# ---------- รูปหลายเหลี่ยม: พื้นที่ด้วย shoelace ----------
def polygon_area(P):
    P = np.asarray(P, float); x, y = P[:, 0], P[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
poly = [(0, 0), (4, 0), (5, 2), (2, 4), (0, 3)]
print("polygon area =", polygon_area(poly))                                           # 15.0
print("unit square  =", polygon_area([(0, 0), (1, 0), (1, 1), (0, 1)]))

# ---------- การชนกัน (collision detection) ----------
def circle_circle(c1, r1, c2, r2):
    return np.hypot(c1[0] - c2[0], c1[1] - c2[1]) <= r1 + r2

def circle_rect(c, r, rect):
    """rect = (xmin, ymin, xmax, ymax)  หาจุดบนกล่องที่ใกล้ศูนย์กลางวงกลมที่สุดด้วย clip"""
    xmin, ymin, xmax, ymax = rect
    qx, qy = np.clip(c[0], xmin, xmax), np.clip(c[1], ymin, ymax)
    return np.hypot(c[0] - qx, c[1] - qy) <= r

print("circle-circle:", circle_circle((0, 0), 1, (1.5, 0), 1), circle_circle((0, 0), 1, (3, 0), 1))
print("circle-rect  :", circle_rect((3, 3), 1, (0, 0, 2.5, 2.5)), circle_rect((4, 3), 1, (0, 0, 2.5, 2.5)))

# ---------- ฉากตัวอย่าง ----------
player_c, player_r = (3.0, 3.0), 1.0
rect = (0.0, 0.0, 2.5, 2.5)
enemy_c, enemy_r = (4.2, 3.3), 0.6
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))

ax = axs[0]
ax.add_patch(plt.Rectangle(rect[:2], rect[2] - rect[0], rect[3] - rect[1], color="C1", alpha=.5))
ax.add_patch(plt.Circle(player_c, player_r, color="C0", alpha=.5))
ax.add_patch(plt.Circle(enemy_c, enemy_r, color="C3", alpha=.5))
ax.text(0.1, 4.2, f"player–box:   {circle_rect(player_c, player_r, rect)}\nplayer–enemy: {circle_circle(player_c, player_r, enemy_c, enemy_r)}")
ax.set_xlim(-1, 6); ax.set_ylim(-1, 5.2); ax.set_aspect("equal"); ax.grid(alpha=.3)
ax.set_title("Collision tests: circle–rectangle, circle–circle")

ax = axs[1]
P = np.array(poly)
ax.add_patch(plt.Polygon(P, color="C2", alpha=.35)); ax.plot(*np.vstack([P, P[:1]]).T, "k-")
ax.text(1.6, 1.6, f"area = {polygon_area(poly):.1f}")
a, b, p = np.array([0, 0.]), np.array([3, 4.]), np.array([4, 1.])
foot = a + np.dot(p - a, b - a) / np.dot(b - a, b - a) * (b - a)
ax.plot([-1, 6], [-4/3, 8], "C0--", lw=1)                    # เส้นตรงผ่าน (0,0), (3,4)
ax.plot(*p, "ro"); ax.plot(*foot, "bs"); ax.plot(*zip(p, foot), "r-")
ax.text(4.1, 0.6, f"d = {dist_point_line(p, a, b):.1f}", color="r")
ax.set_xlim(-1, 6); ax.set_ylim(-1, 5.2); ax.set_aspect("equal"); ax.grid(alpha=.3)
ax.set_title("Polygon area (shoelace) and point-to-line distance")
plt.tight_layout(); plt.show()
