import numpy as np

# ข้อ 1-2 : เกรเดียนและอนุพันธ์ทิศทาง
g1 = lambda x, y: np.array([2*x*y, x**2 + 3])
print("1) grad f(1,2) =", g1(1, 2))
gf = np.array([4.0, 8.0]); u = np.array([3, 4]) / 5
print("2) D_u f =", gf @ u)

# ข้อ 3 : f = x^2 + xy + y^2
H = np.array([[2.0, 1.0], [1.0, 2.0]])
print("3) stationary point:", np.linalg.solve(H, [0, 0]), " eigenvalues:", np.linalg.eigvalsh(H), "-> minimum")

# ข้อ 4 : linear regression ด้วย gradient descent
rng = np.random.default_rng(7); x = rng.uniform(-3, 3, 100); y = -1.5 * x + 2.0 + rng.normal(0, 0.5, 100)
w = b = 0.0
for _ in range(500):
    r = w*x + b - y; w -= 0.05 * 2*np.mean(r*x); b -= 0.05 * 2*np.mean(r)
sol = np.linalg.lstsq(np.column_stack([x, np.ones(100)]), y, rcond=None)[0]
print(f"4) GD: w={w:.4f} b={b:.4f}   lstsq: w={sol[0]:.4f} b={sol[1]:.4f}")

# ข้อ 5 : ขอบเขต eta
Hm = np.diag([2.0, 20.0]); lam = np.linalg.eigvalsh(Hm)
print("5) eta_max =", 2/lam[1], " best eta =", round(2/lam.sum(), 4), " rate =", round((lam[1]-lam[0])/(lam[1]+lam[0]), 4))
for eta in (0.09, 0.1, 0.11):
    z = np.array([1.0, 1.0])
    for _ in range(200): z = z - eta * (Hm @ z)
    print(f"   eta={eta}: |z_200| = {np.linalg.norm(z):.2e}")

# ข้อ 6 : พื้นที่ 1<=r<=2, 0<=theta<=pi/2
n = 2000; r = 1 + (np.arange(n) + 0.5) / n
print("6) area =", round(float(np.sum(r) / n * (np.pi/2)), 6), " 3pi/4 =", round(3*np.pi/4, 6))

# ข้อ 7 : inverse kinematics
l1, l2 = 1.0, 0.8
fk = lambda q: np.array([l1*np.cos(q[0]) + l2*np.cos(q[0]+q[1]), l1*np.sin(q[0]) + l2*np.sin(q[0]+q[1])])
def jac(q):
    s1, c1, s12, c12 = np.sin(q[0]), np.cos(q[0]), np.sin(q[0]+q[1]), np.cos(q[0]+q[1])
    return np.array([[-l1*s1 - l2*s12, -l2*s12], [l1*c1 + l2*c12, l2*c12]])
def ik(t, q0, it=30):
    q = np.array(q0, float)
    for k in range(it):
        e = t - fk(q)
        if np.linalg.norm(e) < 1e-10: return q, k
        q = q + np.linalg.solve(jac(q), e)
    return q, it
q, k = ik(np.array([1.5, 0.8]), [0.3, 0.6]); print("7) target (1.5, 0.8):", q.round(5), "iterations", k, "fk =", fk(q).round(6))
q, k = ik(np.array([1.9, 0.0]), [0.3, 0.6]); print("   target (1.9, 0) is beyond reach 1.8: iterations", k, " residual =", round(float(np.linalg.norm(np.array([1.9, 0.0]) - fk(q))), 3))

# ข้อ 8 : Lagrange  min x^2 + 2y^2  s.t. x + y = 3
K = np.array([[2, 0, -1], [0, 4, -1], [1, 1, 0]], float); sol = np.linalg.solve(K, [0, 0, 3])
print("8) x, y, lambda =", sol, " f =", sol[0]**2 + 2*sol[1]**2)
