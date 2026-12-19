import numpy as np
import matplotlib.pyplot as plt

# (1) เลือกนอร์มต่างกัน จุดที่ "ใกล้ที่สุด" เปลี่ยนได้
pts = np.array([[1., 5.], [4., 4.], [6.5, 0.]]); q = np.array([0., 0.])
for p in (1, 2, np.inf):
    dist = np.linalg.norm(pts - q, ord=p, axis=1)
    print(f"p = {p}: distances = {dist.round(2)}  nearest = point {np.argmin(dist)}")

# (2) Cauchy-Schwarz |a.b| <= |a||b| ทดลองกับเวกเตอร์สุ่ม 100,000 คู่
rng = np.random.default_rng(1)
A = rng.normal(size=(100000, 5)); B = rng.normal(size=(100000, 5))
ratio = np.abs((A * B).sum(1)) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
print("max |cos| over random pairs =", ratio.max().round(4))
a = np.array([1., -2., 3.]); print("parallel b = 3a: |cos| =", abs(a @ (3 * a)) / (np.linalg.norm(a) * np.linalg.norm(3 * a)))

# (3) มิติสูง: เวกเตอร์สุ่มเกือบตั้งฉากกันเสมอ (std ของ cos ~ 1/sqrt(n))
fig, ax = plt.subplots(figsize=(6, 3.4))
for n in (2, 10, 100, 1000):
    A = rng.normal(size=(5000, n)); B = rng.normal(size=(5000, n))
    c = (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
    print(f"n = {n:4d}: std of cos = {c.std():.3f}   1/sqrt(n) = {1/np.sqrt(n):.3f}")
    ax.hist(c, bins=60, range=(-1, 1), density=True, alpha=0.5, label=f"n = {n}")
ax.set_xlabel("cos of angle between two random vectors"); ax.set_ylabel("density"); ax.legend()
plt.tight_layout(); plt.show()
