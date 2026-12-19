import numpy as np
import matplotlib.pyplot as plt

# ข้อมูลสังเคราะห์ 3 มิติ: เซนเซอร์ 3 ตัววัดปริมาณที่เปลี่ยนไปพร้อมกัน (สองปัจจัยแฝง + นอยส์)
rng = np.random.default_rng(0)
n = 400
f1, f2 = rng.normal(0, 3, n), rng.normal(0, 1, n)
X = np.c_[f1 + 0.5 * f2, 0.8 * f1 - 0.4 * f2, 0.3 * f1 + 0.9 * f2] + rng.normal(0, 0.25, (n, 3))
Xc = X - X.mean(0)                                   # ต้องลบค่าเฉลี่ยก่อนเสมอ
C = Xc.T @ Xc / (n - 1)                              # covariance matrix (สมมาตร)
w, V = np.linalg.eigh(C); w, V = w[::-1], V[:, ::-1]  # เรียงจากมากไปน้อย
ratio = w / w.sum()
print("covariance eigenvalues:", w.round(3))
print("explained variance ratio:", ratio.round(4), " cumulative:", np.cumsum(ratio).round(4))
print("first PC direction:", V[:, 0].round(3), " |v| =", np.linalg.norm(V[:, 0]).round(3))

# ลดเหลือ 2 มิติ แล้วสร้างกลับ  error^2 เฉลี่ย = ผลรวมค่าเฉพาะที่ทิ้ง
k = 2
Z = Xc @ V[:, :k]                                    # พิกัดใหม่ (n x 2)
Xr = Z @ V[:, :k].T                                  # สร้างกลับใน 3 มิติ
mse = np.mean(np.sum((Xc - Xr)**2, axis=1)) * n / (n - 1)
print("reconstruction MSE =", mse.round(4), "  discarded eigenvalue =", w[2].round(4))
print("scores are uncorrelated:", np.allclose(np.cov(Z.T), np.diag(w[:k])))

# เทียบกับ SVD ของข้อมูลที่ลบค่าเฉลี่ย: ค่าเอกพจน์^2/(n-1) = ค่าเฉพาะของ covariance
s = np.linalg.svd(Xc, compute_uv=False)
print("SVD route:", (s**2 / (n - 1)).round(3), " same:", np.allclose(s**2 / (n - 1), w))

fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
ax[0].plot(Xc[:, 0], Xc[:, 1], ".", ms=3, alpha=0.5); ax[0].set_title("sensor 1 vs sensor 2 (correlated)", fontsize=9)
ax[0].set_xlabel("sensor 1"); ax[0].set_ylabel("sensor 2"); ax[0].set_aspect("equal")
ax[1].plot(*Z.T, ".", ms=3, alpha=0.5); ax[1].set_title("PCA scores: PC1 vs PC2", fontsize=9)
ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2"); ax[1].set_aspect("equal")
ax[2].bar([1, 2, 3], ratio); ax[2].plot([1, 2, 3], np.cumsum(ratio), "ro-")
ax[2].set_xticks([1, 2, 3]); ax[2].set_title("explained variance ratio", fontsize=9); ax[2].set_xlabel("component")
plt.tight_layout(); plt.show()
