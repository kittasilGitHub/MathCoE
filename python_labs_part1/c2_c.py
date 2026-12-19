import numpy as np
import matplotlib.pyplot as plt

# กรณีศึกษา: หุ่นยนต์ใช้ LiDAR วัดระยะรอบตัว 360 ทิศ  ข้อมูลที่ได้คือ (θ, r) ไม่ใช่ (x, y)
rng = np.random.default_rng(7)
robot = np.array([1.0, 0.5])                           # ตำแหน่งหุ่นในห้อง [-3,3] x [-2,2] (เมตร)
obst_c, obst_r = np.array([2.0, 1.2]), 0.4             # เสา/กล่องกลมหนึ่งจุด

theta = np.radians(np.arange(0, 360, 1.0))
d = np.stack([np.cos(theta), np.sin(theta)])           # เวกเตอร์ทิศของแต่ละลำแสง (2, 360)

# ระยะถึงกำแพงสี่ด้าน
with np.errstate(divide="ignore"):
    tx = np.where(d[0] > 0, (3 - robot[0]) / d[0], (-3 - robot[0]) / d[0])
    ty = np.where(d[1] > 0, (2 - robot[1]) / d[1], (-2 - robot[1]) / d[1])
rng_wall = np.minimum(np.abs(tx), np.abs(ty))

# ระยะถึงวงกลม (แก้สมการกำลังสอง |robot + t d - c|² = R²)
oc = robot - obst_c
b = d.T @ oc                                           # (360,)
disc = b**2 - (oc @ oc - obst_r**2)
t_hit = np.where(disc >= 0, -b - np.sqrt(np.clip(disc, 0, None)), np.inf)
t_hit = np.where(t_hit > 0, t_hit, np.inf)
ranges = np.minimum(rng_wall, t_hit) + rng.normal(0, 0.01, theta.size)   # + noise 1 cm

# แปลง (θ, r) -> (x, y) ในกรอบของห้อง
pts = robot[:, None] + ranges * d
print("scan points:", pts.shape[1], " range min/max =", ranges.min().round(2), ranges.max().round(2), "m")

# หาสิ่งกีดขวางที่ใกล้ที่สุดในมุมมองด้านหน้า ±45° ของทิศ 0°
front = (theta <= np.radians(45)) | (theta >= np.radians(315))
i = np.argmin(np.where(front, ranges, np.inf))
print(f"nearest in front: {ranges[i]:.2f} m at bearing {np.degrees(theta[i]):.0f}°")

fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.plot(*pts, ".", ms=3, label="LiDAR points")
ax.plot(*robot, "r^", ms=10, label="robot")
ax.plot(*(robot + ranges[i] * d[:, i]), "gs", label="nearest ahead")
ax.set_aspect("equal"); ax.legend(loc="lower left"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
ax.set_title("360° scan converted from polar to Cartesian")
plt.show()
