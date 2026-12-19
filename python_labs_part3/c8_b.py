import numpy as np
import matplotlib.pyplot as plt

# f(x) = 1/2 x^T H x : H มีค่าเฉพาะ lam_min, lam_max  (บทที่ 7)
def run(H, eta, x0, steps):
    x = np.array(x0, float); path = [x.copy()]
    for _ in range(steps):
        x = x - eta * (H @ x); path.append(x.copy())
    return np.array(path)

H = np.diag([1.0, 10.0])
lam = np.linalg.eigvalsh(H)
print("eigenvalues of Hessian:", lam, " condition number =", lam[1] / lam[0])
print("eta must be < 2/lam_max =", 2 / lam[1], "; best eta = 2/(lam_min+lam_max) =", round(2 / lam.sum(), 4))

x0 = [10.0, 1.0]
for eta in (0.01, 0.1, 0.18, 0.19, 0.2, 0.21):
    path = run(H, eta, x0, 100)
    print(f"eta={eta:5.2f}  |x_100| = {np.linalg.norm(path[-1]):.3e}")

# จำนวนรอบที่ต้องใช้เพื่อให้ |x| < 1e-6 เมื่อ condition number เพิ่มขึ้น
def steps_needed(kappa, tol=1e-6):
    H = np.diag([1.0, kappa]); eta = 2 / (1 + kappa)     # eta ที่ดีที่สุด
    x = np.array([1.0, 1.0]); n = 0
    while np.linalg.norm(x) > tol and n < 200000:
        x = x - eta * (H @ x); n += 1
    return n
for kappa in (1, 10, 100, 1000):
    print(f"kappa={kappa:5d}  steps = {steps_needed(kappa)}")

# Momentum (heavy ball) แก้ปัญหา zigzag ได้บางส่วน
def run_mom(H, eta, beta, x0, steps):
    x = np.array(x0, float); v = np.zeros(2); path = [x.copy()]
    for _ in range(steps):
        v = beta * v - eta * (H @ x); x = x + v; path.append(x.copy())
    return np.array(path)
Hh = np.diag([1.0, 50.0]); x0 = [10.0, 1.0]
p_gd = run(Hh, 2 / 51, x0, 60); p_mo = run_mom(Hh, 0.02, 0.9, x0, 60)
print("kappa=50: |x_60| plain GD =", f"{np.linalg.norm(p_gd[-1]):.2e}", " momentum =", f"{np.linalg.norm(p_mo[-1]):.2e}")

fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
X, Y = np.meshgrid(np.linspace(-1, 11, 200), np.linspace(-3, 3, 200))
for a, (eta, ttl) in zip(ax[:2], [(0.18, "eta = 0.18 (converges, zigzag)"), (0.21, "eta = 0.21 > 2/10 (diverges)")]):
    a.contour(X, Y, 0.5 * (X**2 + 10 * Y**2), 14, cmap="Greys")
    pth = run(H, eta, x0, 12 if eta > 0.2 else 40); a.plot(*pth.T, "r.-", ms=4); a.set_title(ttl, fontsize=9)
    a.set_xlim(-1, 11); a.set_ylim(-3, 3)
ks = [1, 10, 100, 1000]; ax[2].loglog(ks, [steps_needed(k) for k in ks], "o-")
ax[2].set_xlabel("condition number kappa"); ax[2].set_ylabel("steps to reach 1e-6"); ax[2].set_title("Steps grow linearly with kappa", fontsize=9); ax[2].grid(True, which="both", alpha=.3)
plt.tight_layout(); plt.show()
