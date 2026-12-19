import numpy as np
from math import factorial
import matplotlib.pyplot as plt
from scipy.interpolate import BarycentricInterpolator

# ทฤษฎีความคลาดเคลื่อน: f(x) - P_n(x) = f^(n+1)(xi)/(n+1)! * prod (x - x_i)
f = np.sin; a, b = 0.0, np.pi
def interp_err(n, nodes="equi"):
    k = np.arange(n + 1)
    xs = np.linspace(a, b, n + 1) if nodes == "equi" else (a + b) / 2 + (b - a) / 2 * np.cos((2 * k + 1) * np.pi / (2 * n + 2))
    t = np.linspace(a, b, 2001)
    # คำนวณด้วย barycentric form (เสถียร)
    P = BarycentricInterpolator(xs, f(xs)); err = np.max(np.abs(P(t) - f(t)))
    omega = np.max(np.abs(np.prod([t - x for x in xs], axis=0)))
    bound = omega / factorial(n + 1)                     # |f^(n+1)| <= 1 สำหรับ sin
    return err, bound, omega
print(" n   max error    bound(omega/(n+1)!)   max|omega(x)|")
rows = []
for n in (1, 2, 3, 4, 6, 8, 10, 14):
    e, bd, om = interp_err(n); rows.append((n, e, bd)); print(f"{n:2d}  {e:10.2e}   {bd:12.2e}          {om:9.3e}")
# ตัวอย่างด้วยมือ: sin(x) ที่ x = pi/4 โดยใช้จุด 0, pi/2 และ pi (n=2)
xs = np.array([0, np.pi/2, np.pi]); ys = np.sin(xs); x0 = np.pi/4
L = [(x0 - xs[j]) / (xs[i] - xs[j]) for i in range(3) for j in range(3) if j != i]
P2 = ys[0]*(L[0]*L[1]) + ys[1]*(L[2]*L[3]) + ys[2]*(L[4]*L[5])
bound = np.abs(np.prod(x0 - xs)) / 6
print(f"quadratic through 0, pi/2, pi at pi/4: P = {P2:.6f}, sin = {np.sin(x0):.6f}, error = {abs(P2 - np.sin(x0)):.4f}, bound = {bound:.4f}")
# ความคลาดเคลื่อนของ linear interpolation: |f''| h^2 / 8
h = 0.1; xx = np.linspace(0, 1, 11); t = np.linspace(0, 1, 5001)
print(f"linear interpolation of sin with h=0.1: max error = {np.max(np.abs(np.interp(t, xx, np.sin(xx)) - np.sin(t))):.2e}  bound max|f''| h^2/8 = {np.sin(1)*h*h/8:.2e}")

# เพิ่ม n แล้ว error ลดแบบ super-exponential จนถึงพื้น round-off
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].semilogy([r[0] for r in rows], [r[1] for r in rows], "o-", label="actual max error"); ax[0].semilogy([r[0] for r in rows], [r[2] for r in rows], "s--", label="theoretical bound")
ax[0].set_xlabel("degree n"); ax[0].legend(fontsize=8); ax[0].grid(True, which="both", alpha=.3); ax[0].set_title("sin x on [0, pi], equispaced nodes", fontsize=9)
t = np.linspace(a, b, 400); xs6 = np.linspace(a, b, 5); ax[1].plot(t, np.prod([t - x for x in xs6], axis=0), label="omega(x) = prod (x - x_i), n = 4"); ax[1].plot(xs6, np.zeros(5), "ko"); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8); ax[1].set_title("node polynomial: small in the middle, large near the ends", fontsize=9)
plt.tight_layout(); plt.show()
