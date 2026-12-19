import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)
n = 200
x = rng.uniform(0, 10, n)
y = 3.0 * x + 5.0 + rng.normal(0, 2.0, n)               # ค่าจริง w=3, b=5 + noise

# Loss: MSE(w,b) = mean((w x + b - y)^2)
def loss(w, b): return np.mean((w * x + b - y) ** 2)
def grad(w, b):
    r = w * x + b - y
    return np.array([2 * np.mean(r * x), 2 * np.mean(r)])

# ตรวจเกรเดียนด้วยตัวเลข (gradient check)
w0, b0 = 0.5, 0.5; h = 1e-6
num = np.array([(loss(w0 + h, b0) - loss(w0 - h, b0)) / (2 * h), (loss(w0, b0 + h) - loss(w0, b0 - h)) / (2 * h)])
print("grad check max diff:", f"{np.max(np.abs(num - grad(w0, b0))):.1e}")

# Hessian ของ MSE คงที่: H = 2 [[mean x^2, mean x],[mean x, 1]]
Hs = 2 * np.array([[np.mean(x**2), np.mean(x)], [np.mean(x), 1.0]])
lam = np.linalg.eigvalsh(Hs)
print("Hessian eigenvalues:", lam.round(3), " -> eta < 2/lam_max =", round(2 / lam[1], 4), " kappa =", round(lam[1] / lam[0], 1))

def gd(eta, steps, standardize=False):
    xs = (x - x.mean()) / x.std() if standardize else x
    w = b = 0.0; hist = []
    for _ in range(steps):
        r = w * xs + b - y
        gw, gb = 2 * np.mean(r * xs), 2 * np.mean(r)
        w -= eta * gw; b -= eta * gb
        hist.append(np.mean((w * xs + b - y) ** 2))
    return w, b, np.array(hist)

w, b, h1 = gd(0.01, 2000)
print(f"GD raw x,  eta=0.01, 2000 steps: w={w:.4f} b={b:.4f} loss={h1[-1]:.4f}")
w2, b2, h2 = gd(0.1, 100, standardize=True)
w2o = w2 / x.std(); b2o = b2 - w2 * x.mean() / x.std()
print(f"GD standardized x, eta=0.1, 100 steps: w={w2o:.4f} b={b2o:.4f} loss={h2[-1]:.4f}")

A = np.column_stack([x, np.ones(n)])
sol = np.linalg.lstsq(A, y, rcond=None)[0]
print(f"closed form (lstsq):  w={sol[0]:.4f} b={sol[1]:.4f} loss={loss(*sol):.4f}")
print("true parameters: w=3 b=5; noise variance =", 4.0)

fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
ax[0].scatter(x, y, s=8, alpha=.5); xx = np.linspace(0, 10, 2); ax[0].plot(xx, sol[0] * xx + sol[1], "r"); ax[0].set_title("data and fitted line", fontsize=9)
ax[1].semilogy(h1, label="raw x (eta=0.01)"); ax[1].semilogy(h2, label="standardized x (eta=0.1)")
ax[1].set_xlabel("iteration"); ax[1].set_ylabel("MSE loss"); ax[1].legend(fontsize=8); ax[1].set_title("loss vs iteration", fontsize=9)
W, Bv = np.meshgrid(np.linspace(0, 6, 120), np.linspace(-5, 15, 120))
Z = np.array([[loss(a, c) for a in W[0]] for c in Bv[:, 0]])
ax[2].contour(W, Bv, Z, 30, cmap="viridis"); ax[2].plot(*sol, "r*", ms=10); ax[2].set_xlabel("w"); ax[2].set_ylabel("b"); ax[2].set_title("loss contours: a narrow valley", fontsize=9)
plt.tight_layout(); plt.show()
