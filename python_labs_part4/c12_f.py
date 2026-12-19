import numpy as np
import matplotlib.pyplot as plt

# กรณีศึกษา: จากเวลารันที่วัดได้ ประมาณ complexity ของอัลกอริทึม  t(n) = a n^b  ->  ln t = ln a + b ln n  (เชิงเส้น!)
rng = np.random.default_rng(11)
n = np.array([1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6])
true_t = 3e-8 * n * np.log2(n)                                    # อัลกอริทึมจริงเป็น n log n (วินาที)
t = true_t * np.exp(rng.normal(0, 0.05, n.size))                  # noise แบบคูณ ~5%
X = np.column_stack([np.ones_like(n), np.log(n)]); coef = np.linalg.lstsq(X, np.log(t), rcond=None)[0]
b, a = coef[1], np.exp(coef[0]); res = np.log(t) - X @ coef; s2 = res @ res / (n.size - 2); cov = s2 * np.linalg.inv(X.T @ X); se_b = np.sqrt(cov[1, 1])
R2 = 1 - res @ res / np.sum((np.log(t) - np.log(t).mean())**2)
print(f"power-law fit  t = a n^b :  b = {b:.3f} +/- {1.96*se_b:.3f} (95%),  a = {a:.2e},  R^2 = {R2:.4f}")
print("(b slightly above 1 is expected for n log n over this range; a pure power law cannot be exactly n log n)")

# แบบจำลองเปรียบเทียบด้วย SSE ในโดเมน log:  (1) a n^b   (2) a n log n   (3) a n^2
def sse_model(basis): 
    shape = np.log(basis(n)); lna = np.mean(np.log(t) - shape); r = np.log(t) - shape - lna; return float(r @ r), float(np.exp(lna))
for name, basis in (("a * n", lambda n: n), ("a * n log2 n", lambda n: n * np.log2(n)), ("a * n^2", lambda n: n**2)):
    sse, aa = sse_model(basis); print(f"  fixed shape {name:14s}: SSE(log) = {sse:.4f}   a = {aa:.2e}   RMS log-error = {np.sqrt(sse / n.size):.3f}")
# ทำนายเวลาที่ n = 1e7 และ 1e8 (extrapolation!)
for nn in (1e7, 1e8):
    true = 3e-8 * nn * np.log2(nn); pw = a * nn**b; sh = sse_model(lambda n: n * np.log2(n))[1] * nn * np.log2(nn)
    print(f"predict t({nn:.0e}):  true = {true:8.1f} s   power law = {pw:8.1f} s ({100*(pw/true-1):+.1f}%)   n log n model = {sh:8.1f} s ({100*(sh/true-1):+.1f}%)")
# fit ในโดเมน log vs fit ตรงๆ ด้วยน้ำหนัก: noise แบบคูณ ต้องใช้ log
print("residual std in log domain:", round(float(np.sqrt(s2)), 4), "(true noise std 0.05)")
# เมื่อ fit เฉพาะ n เล็ก ผลต่าง
m = n <= 2e4; Xs = X[m]; cs = np.linalg.lstsq(Xs, np.log(t[m]), rcond=None)[0]
print(f"fit only n <= 2e4 ({m.sum()} points): b = {cs[1]:.3f}; predicts t(1e6) = {np.exp(cs[0]) * 1e6**cs[1]:.3f} s vs true {3e-8*1e6*np.log2(1e6):.3f} s")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].loglog(n, t, "ko", label="measured"); nn = np.logspace(3, 8, 100)
ax[0].loglog(nn, a * nn**b, "r", label=f"power law, b = {b:.2f}"); ax[0].loglog(nn, sse_model(lambda n: n * np.log2(n))[1] * nn * np.log2(nn), "b--", label="a n log n")
ax[0].loglog(nn, 3e-8 * nn * np.log2(nn), "g:", label="truth"); ax[0].set_xlabel("n"); ax[0].set_ylabel("time (s)"); ax[0].legend(fontsize=8); ax[0].grid(True, which="both", alpha=.3); ax[0].set_title("log-log fit: slope = exponent", fontsize=9)
ax[1].semilogx(n, res, "o-"); ax[1].axhline(0, color="k", lw=.5); ax[1].set_xlabel("n"); ax[1].set_ylabel("residual in ln t"); ax[1].grid(alpha=.3); ax[1].set_title("residuals of the power-law fit (noise std = 0.05)", fontsize=9)
plt.tight_layout(); plt.show()
