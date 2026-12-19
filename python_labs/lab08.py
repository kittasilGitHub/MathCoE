import numpy as np
import matplotlib.pyplot as plt

f = lambda x, y: (x - 1)**2 + 2 * (y + 2)**2
grad = lambda p: np.array([2 * (p[0] - 1), 4 * (p[1] + 2)])

# เกรเดียนวิเคราะห์ vs ตัวเลข (central difference)
def num_grad(f, p, h=1e-5):
    g = np.zeros_like(p)
    for i in range(len(p)):
        e = np.zeros_like(p); e[i] = h
        g[i] = (f(*(p + e)) - f(*(p - e))) / (2 * h)
    return g
p = np.array([3., 0.]); print(grad(p), num_grad(f, p).round(6))      # [4. 8.]

# Gradient descent
p = np.array([4., 3.]); path = [p.copy()]
for _ in range(40):
    p = p - 0.1 * grad(p); path.append(p.copy())
path = np.array(path); print("final =", p.round(4))                  # ~[1, -2]
X, Y = np.meshgrid(np.linspace(-1, 5, 200), np.linspace(-4, 4, 200))
plt.contour(X, Y, f(X, Y), 25); plt.plot(*path.T, "r.-"); plt.show()

# ผลของ learning rate
for lr in (0.05, 0.4, 0.55):
    p = np.array([4., 3.])
    for _ in range(50): p = p - lr * grad(p)
    print(lr, np.linalg.norm(p - [1, -2]).round(6))                  # lr=0.55 > 0.5 จึงแตก (diverge)

# Jacobian ของการแปลงพิกัดเชิงขั้ว (r, theta) -> (x, y)
def J(r, th): return np.array([[np.cos(th), -r * np.sin(th)], [np.sin(th), r * np.cos(th)]])
print("det J = r =", np.linalg.det(J(2, 0.7)).round(6))              # 2.0

# Jacobian ของแขนกล 2 ข้อ: ความเร็วปลายแขน = J * ความเร็วข้อต่อ
l1, l2 = 1.0, 0.8
def fk(q): return np.array([l1*np.cos(q[0]) + l2*np.cos(q[0]+q[1]), l1*np.sin(q[0]) + l2*np.sin(q[0]+q[1])])
q = np.array([0.5, 0.8]); h = 1e-6
Jq = np.column_stack([(fk(q + h*e) - fk(q - h*e)) / (2*h) for e in np.eye(2)])
print(Jq.round(4)); print("tip velocity =", (Jq @ np.array([0.1, 0.2])).round(4))
