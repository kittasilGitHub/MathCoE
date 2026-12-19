import numpy as np
import matplotlib.pyplot as plt

f = lambda x, y: (x - 1)**2 + 2 * (y + 2)**2          # ฟังก์ชันตัวอย่างในบท
grad = lambda p: np.array([2 * (p[0] - 1), 4 * (p[1] + 2)])

def num_grad(f, p, h=1e-5):                            # central difference
    g = np.zeros_like(p)
    for i in range(len(p)):
        e = np.zeros_like(p); e[i] = h
        g[i] = (f(*(p + e)) - f(*(p - e))) / (2 * h)
    return g

p = np.array([3.0, 0.0])
print("analytic grad  =", grad(p))
print("numeric grad   =", num_grad(f, p).round(6))

# อนุพันธ์ทิศทาง D_u f = grad . u  ลองทุกทิศ แล้วดูว่าทิศไหนเพิ่มเร็วที่สุด
angles = np.radians(np.arange(0, 360, 1.0))
U = np.column_stack([np.cos(angles), np.sin(angles)])
D = U @ grad(p)
best = np.degrees(angles[np.argmax(D)])
g_ang = np.degrees(np.arctan2(grad(p)[1], grad(p)[0]))
print(f"best direction = {best:.0f} deg, gradient direction = {g_ang:.1f} deg")
print(f"max D_u f = {D.max():.4f}, |grad| = {np.linalg.norm(grad(p)):.4f}")
print("D_u f along level curve direction (perpendicular):", round(float(np.array([-8, 4]) / np.hypot(8, 4) @ grad(p)), 12))

# ตรวจอนุพันธ์ทิศทางกับการเดินจริงเป็นขั้นเล็กๆ
u = np.array([1, 1]) / np.sqrt(2); t = 1e-6
print("D_u f by formula :", round(float(grad(p) @ u), 6))
print("D_u f by stepping:", round((f(*(p + t * u)) - f(*p)) / t, 6))

# กฎลูกโซ่: g(t) = f(x(t), y(t)) เมื่อ x = cos t, y = sin t
x_t = lambda t: np.cos(t); y_t = lambda t: np.sin(t)
t0 = 0.8
pt = np.array([x_t(t0), y_t(t0)]); dxy = np.array([-np.sin(t0), np.cos(t0)])
print("chain rule  df/dt =", round(float(grad(pt) @ dxy), 6))
h = 1e-6
print("numeric     df/dt =", round((f(x_t(t0 + h), y_t(t0 + h)) - f(x_t(t0 - h), y_t(t0 - h))) / (2 * h), 6))

# ภาพ: contour + เกรเดียน (ตั้งฉากกับเส้นชั้นระดับ)
X, Y = np.meshgrid(np.linspace(-2, 5, 200), np.linspace(-5, 2, 200))
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
cs = ax[0].contour(X, Y, f(X, Y), 14, cmap="viridis")
for q in [(3, 0), (-1, -4), (2, -3.5), (0, 1), (4, -2)]:
    q = np.array(q, float); g = grad(q); g = g / np.linalg.norm(g)
    ax[0].arrow(q[0], q[1], 0.7 * g[0], 0.7 * g[1], head_width=0.12, color="crimson", length_includes_head=True)
ax[0].plot(1, -2, "k*", ms=12); ax[0].set_aspect("equal"); ax[0].set_title("Gradient is perpendicular to level curves")
ax[1].plot(np.degrees(angles), D, color="tab:blue")
ax[1].axvline(best, color="crimson", ls="--"); ax[1].axhline(0, color="gray", lw=0.6)
ax[1].set_xlabel("direction u (degrees)"); ax[1].set_ylabel("D_u f at (3, 0)"); ax[1].set_title(f"Directional derivative peaks at the gradient (max = |grad| = {np.linalg.norm(grad(p)):.2f})")
ax[1].title.set_fontsize(9)
plt.tight_layout(); plt.show()
