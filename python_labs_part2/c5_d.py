import numpy as np
import matplotlib.pyplot as plt

def locate(P, d):
    """หาตำแหน่งจากระยะ d ถึงสถานีฐาน P (m x 2): ลบสมการวงกลมข้อแรกให้เป็นเชิงเส้น"""
    A = 2 * (P[1:] - P[0])
    b = d[0]**2 - d[1:]**2 + (P[1:]**2).sum(1) - (P[0]**2).sum()
    return np.linalg.lstsq(A, b, rcond=None)[0], A

true = np.array([3., 4.])
P3 = np.array([[0, 0], [10, 0], [0, 10]], float)
d = np.linalg.norm(P3 - true, axis=1)
est, A = locate(P3, d)
print("exact distances -> position =", est.round(6), " cond(A) =", round(np.linalg.cond(A), 2))

# ใส่นอยส์ในระยะ sigma = 0.1 แล้วเพิ่มจำนวนสถานี
rng = np.random.default_rng(0)
allP = np.array([[0, 0], [10, 0], [0, 10], [10, 10], [5, -2], [-2, 5], [12, 6], [6, 12]], float)
print("stations  RMS error (m), 2000 trials")
rms = []
for m in (3, 4, 6, 8):
    P = allP[:m]; err = []
    for _ in range(2000):
        dn = np.linalg.norm(P - true, axis=1) + rng.normal(0, 0.1, m)
        err.append(np.linalg.norm(locate(P, dn)[0] - true))
    rms.append(np.sqrt(np.mean(np.square(err)))); print(f"   {m}       {rms[-1]:.3f}")

# สถานีเรียงเป็นเส้นตรง: A ไม่เต็มอันดับ -> ไม่รู้ว่าอยู่เหนือหรือใต้เส้น
Pc = np.array([[0, 0], [5, 0], [10, 0]], float)
dc = np.linalg.norm(Pc - true, axis=1); _, Ac = locate(Pc, dc)
print("collinear stations: rank A =", np.linalg.matrix_rank(Ac), " (need 2)")
print("  position (3, 4) and mirror (3, -4) give the same distances:",
      np.allclose(np.linalg.norm(Pc - np.array([3, -4.]), axis=1), dc))

fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
P = allP[:4]; dn = np.linalg.norm(P - true, axis=1) + rng.normal(0, 0.1, 4); e = locate(P, dn)[0]
for p, r in zip(P, dn): ax[0].add_patch(plt.Circle(p, r, fill=False, color="gray", lw=0.8))
ax[0].plot(*P.T, "k^", label="stations"); ax[0].plot(*true, "g*", ms=12, label="true")
ax[0].plot(*e, "rx", ms=9, label="estimate"); ax[0].set_aspect("equal")
ax[0].set_xlim(-3, 14); ax[0].set_ylim(-3, 14); ax[0].legend(fontsize=7); ax[0].set_title("4 stations, noise 0.1 m")
ax[1].plot((3, 4, 6, 8), rms, "o-"); ax[1].set_xlabel("number of stations"); ax[1].set_ylabel("RMS error (m)")
ax[1].grid(True); ax[1].set_title("more stations, smaller error")
plt.tight_layout(); plt.show()
