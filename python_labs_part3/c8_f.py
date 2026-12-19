import numpy as np
import matplotlib.pyplot as plt

# Jacobian ของการแปลงพิกัด (r, theta) -> (x, y)
def J(r, th): return np.array([[np.cos(th), -r*np.sin(th)], [np.sin(th), r*np.cos(th)]])
print("det J(2, 0.7) =", round(np.linalg.det(J(2, 0.7)), 6), "= r")

# พื้นที่วงกลมรัศมี R: integral det J dr dtheta = R^2 pi  (ตรวจด้วย midpoint rule)
R = 3.0; nr, nt = 400, 400
r = (np.arange(nr) + 0.5) * R / nr; area = np.sum(r) * (R / nr) * (2*np.pi / nt) * nt
print(f"area by sum r dr dtheta = {area:.6f}, pi R^2 = {np.pi*R**2:.6f}")
# เทียบ Monte Carlo ด้วย dxdy
rng = np.random.default_rng(0); N = 200000
pts = rng.uniform(-R, R, (N, 2)); print("Monte Carlo area =", round(float(np.mean(np.hypot(*pts.T) <= R) * (2*R)**2), 3))
# integral e^{-(x^2+y^2)} dA ทั้งระนาบ = pi   (ใช้ r dr dtheta)
rr = (np.arange(200000) + 0.5) * 8 / 200000
print("Gaussian integral:", round(float(np.sum(np.exp(-rr**2) * rr) * (8/200000) * 2*np.pi), 6), "  pi =", round(np.pi, 6), "  => int e^-x^2 dx = sqrt(pi) =", round(np.sqrt(np.pi), 6))

# Jacobian ของฟังก์ชันค่าเวกเตอร์ F: R^3 -> R^2 และ linearization  F(x+d) ~ F(x) + J d
F = lambda v: np.array([v[0]*v[1] + np.sin(v[2]), v[0]**2 - v[1]*v[2]])
JF = lambda v: np.array([[v[1], v[0], np.cos(v[2])], [2*v[0], -v[2], -v[1]]])
x0 = np.array([1.0, 2.0, 0.5])
for s in (1e-1, 1e-2, 1e-3):
    d = s * np.array([1, -1, 2.0]); err = np.linalg.norm(F(x0 + d) - F(x0) - JF(x0) @ d)
    print(f"|d|={np.linalg.norm(d):.4f}  linearization error = {err:.2e}")

# Backpropagation = กฎลูกโซ่ผ่านเมทริกซ์ Jacobian : โครงข่ายเล็ก y = w2 . tanh(W1 x + b1) + b2
rng = np.random.default_rng(3)
W1 = rng.normal(size=(4, 3)); b1 = rng.normal(size=4); w2 = rng.normal(size=4); b2 = 0.3
xin = rng.normal(size=3); target = 1.0
def forward(W1, b1, w2, b2):
    a = np.tanh(W1 @ xin + b1); y = w2 @ a + b2; return a, y, 0.5 * (y - target)**2
a, y, L = forward(W1, b1, w2, b2)
dy = y - target; dw2 = dy * a; db2 = dy
da = dy * w2; dz = da * (1 - a**2); dW1 = np.outer(dz, xin); db1 = dz
# ตรวจกับตัวเลข
def num(setter, base, h=1e-6):
    g = np.zeros_like(base)
    for idx in np.ndindex(base.shape):
        p = base.copy(); p[idx] += h; m = base.copy(); m[idx] -= h
        g[idx] = (setter(p) - setter(m)) / (2*h)
    return g
gW1 = num(lambda W: forward(W, b1, w2, b2)[2], W1)
gw2 = num(lambda w: forward(W1, b1, w, b2)[2], w2)
print("backprop vs numeric: dW1", f"{np.abs(gW1 - dW1).max():.1e}", " dw2", f"{np.abs(gw2 - dw2).max():.1e}")
print("number of parameters:", W1.size + b1.size + w2.size + 1, "  numeric gradient needs", 2*(W1.size + b1.size + w2.size + 1), "forward passes; backprop needs 1 forward + 1 backward")

fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
rg, tg = np.meshgrid(np.linspace(0.2, 2, 8), np.linspace(0, 2*np.pi, 13))
for k in range(rg.shape[1]): ax[0].plot(rg[:, k]*np.cos(tg[:, k]), rg[:, k]*np.sin(tg[:, k]), color="tab:blue", lw=.8)
for k in range(rg.shape[0]): ax[0].plot(rg[k]*np.cos(tg[k]), rg[k]*np.sin(tg[k]), color="tab:red", lw=.8)
ax[0].set_aspect("equal"); ax[0].set_title("polar grid in (x, y): cell area = r dr dtheta (bigger far away)", fontsize=9)
ax[1].loglog([1e-1*np.sqrt(6), 1e-2*np.sqrt(6), 1e-3*np.sqrt(6)], [np.linalg.norm(F(x0 + s*np.array([1,-1,2.0])) - F(x0) - JF(x0) @ (s*np.array([1,-1,2.0]))) for s in (1e-1, 1e-2, 1e-3)], "o-", label="error")
ax[1].loglog([0.1, 0.0025], [0.1**2, 0.0025**2], "k--", label="slope 2"); ax[1].set_xlabel("|d|"); ax[1].set_ylabel("linearization error"); ax[1].legend(); ax[1].set_title("error shrinks like |d|^2", fontsize=9)
plt.tight_layout(); plt.show()
