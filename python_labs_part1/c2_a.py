import numpy as np
import matplotlib.pyplot as plt

def to_polar(x, y):
    return np.hypot(x, y), np.arctan2(y, x)          # (r, theta) theta อยู่ใน (-π, π]

def to_cart(r, theta):
    return r * np.cos(theta), r * np.sin(theta)

# เทียบ arctan(y/x) กับ arctan2(y, x) ในทั้งสี่ควอดรันท์
pts = [(3, 4), (-3, 4), (-3, -4), (3, -4), (0, 2), (-2, 0)]
print(" (x, y)      r     arctan(y/x)  arctan2(y,x)   (องศา)")
for x, y in pts:
    r, th = to_polar(x, y)
    with np.errstate(divide="ignore"):
        naive = np.degrees(np.arctan(y / x)) if x != 0 else float("nan")
    print(f"({x:>2},{y:>2})  {r:6.3f}  {naive:>10.2f}   {np.degrees(th):>10.2f}")

# ย้อนกลับได้: cartesian -> polar -> cartesian
x, y = -3.0, 4.0
print("round trip:", np.round(to_cart(*to_polar(x, y)), 10))

# ภาพ: จุด P = (-3, 4) พร้อมรัศมีและมุม
r, th = to_polar(-3, 4)
fig, ax = plt.subplots(figsize=(5, 5))
for rr in (1, 2, 3, 4, 5):
    ax.add_patch(plt.Circle((0, 0), rr, fill=False, color="0.8"))
ax.axhline(0, color="k", lw=.6); ax.axvline(0, color="k", lw=.6)
ax.plot([0, -3], [0, 4], "r-", lw=2); ax.plot(-3, 4, "ro")
t = np.linspace(0, th, 50); ax.plot(0.8 * np.cos(t), 0.8 * np.sin(t), "b-")
ax.annotate(f"P(−3, 4)\nr = {r:.0f}, θ = {np.degrees(th):.1f}°", (-3, 4), textcoords="offset points", xytext=(-20, 22))
ax.text(0.9, 0.5, "θ", color="b")
for q, (a, b) in zip(("I", "II", "III", "IV"), ((3.5, 3.5), (-4, 3.5), (-4, -3.7), (3.5, -3.7))):
    ax.text(a, b, "Quadrant " + q, color="0.4")
ax.set_xlim(-5.5, 5.5); ax.set_ylim(-5.5, 6.5); ax.set_aspect("equal")
ax.set_title("Polar coordinates (r, θ) of a point"); ax.set_xlabel("x"); ax.set_ylabel("y")
plt.show()
