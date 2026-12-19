import numpy as np
import matplotlib.pyplot as plt

# ภาพสังเคราะห์ 128 x 128: ไล่เฉด + วงกลม + แถบลาย + นอยส์เล็กน้อย
n = 128
y, x = np.mgrid[0:n, 0:n] / (n - 1)
img = 0.3 * x + 0.2 * y
img += 0.5 * ((x - 0.5)**2 + (y - 0.5)**2 < 0.08)
img += 0.15 * (np.sin(2 * np.pi * 8 * x) > 0) * (y > 0.75)
img += 0.01 * np.random.default_rng(0).normal(size=img.shape)

U, s, Vt = np.linalg.svd(img, full_matrices=False)
def approx(k): return (U[:, :k] * s[:k]) @ Vt[:k]
print("k   storage   ratio   rel.error")
for k in (1, 3, 5, 10, 20, 40):
    store = k * (n + n + 1)
    err = np.linalg.norm(img - approx(k)) / np.linalg.norm(img)
    print(f"{k:2d}  {store:7d}  {store / img.size:6.1%}  {err:8.4f}")

# ทฤษฎีบท Eckart-Young: error^2 ของ rank-k ดีที่สุด = ผลรวมของ s_i^2 ที่ถูกตัดทิ้ง
k = 10
print("check:", np.isclose(np.linalg.norm(img - approx(k)), np.sqrt((s[k:]**2).sum())))
k99 = int(np.searchsorted(np.cumsum(s**2) / np.sum(s**2), 0.999)) + 1
print("k for 99.9% of energy =", k99)

fig, ax = plt.subplots(1, 5, figsize=(13, 2.9))
for a, (t, I) in zip(ax[:3], (("original", img), ("rank 5", approx(5)), ("rank 20", approx(20)))):
    a.imshow(I, cmap="gray", vmin=0, vmax=1); a.set_title(t); a.axis("off")
ax[3].semilogy(s, "o-", ms=3); ax[3].set_title("singular values"); ax[3].set_xlabel("i")
ks = np.arange(1, 41)
ax[4].plot(ks, [np.linalg.norm(img - approx(k)) / np.linalg.norm(img) for k in ks])
ax[4].set_title("relative error vs k"); ax[4].set_xlabel("k"); ax[4].grid(True)
plt.tight_layout(); plt.show()
