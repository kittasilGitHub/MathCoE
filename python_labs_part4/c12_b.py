import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(4)
f = lambda x: np.sin(2 * np.pi * x)
x_tr = np.sort(rng.uniform(0, 1, 20)); y_tr = f(x_tr) + rng.normal(0, 0.25, 20)
x_te = np.sort(rng.uniform(0, 1, 200)); y_te = f(x_te) + rng.normal(0, 0.25, 200)
cheb = lambda x, d: np.polynomial.chebyshev.chebvander(2 * x - 1, d)        # ฐาน Chebyshev (บทที่ 10): cond ต่ำ
rmse = lambda a, b: np.sqrt(np.mean((a - b)**2))
print("degree  train RMSE   test RMSE")
degs = list(range(0, 16)); tr, te = [], []
for d in degs:
    c = np.linalg.lstsq(cheb(x_tr, d), y_tr, rcond=None)[0]
    tr.append(rmse(cheb(x_tr, d) @ c, y_tr)); te.append(rmse(cheb(x_te, d) @ c, y_te))
    if d in (0, 1, 2, 3, 4, 5, 7, 9, 12, 15): print(f"{d:6d}   {tr[-1]:9.4f}   {te[-1]:9.4f}")
best = int(np.argmin(te)); print("lowest test error at degree", best, f"(test RMSE {te[best]:.4f}); noise level is 0.25")
print("degree 15 has 16 parameters for 20 points: train RMSE", round(tr[15], 4), " test RMSE", round(te[15], 2))

# k-fold cross-validation ใช้เลือกดีกรีโดยไม่แตะข้อมูลทดสอบ
def cv_error(d, k=5):
    idx = np.arange(20); rng2 = np.random.default_rng(0); rng2.shuffle(idx); folds = np.array_split(idx, k); err = []
    for i in range(k):
        te_i = folds[i]; tr_i = np.concatenate([folds[j] for j in range(k) if j != i])
        c = np.linalg.lstsq(cheb(x_tr[tr_i], d), y_tr[tr_i], rcond=None)[0]; err.append(np.mean((cheb(x_tr[te_i], d) @ c - y_tr[te_i])**2))
    return np.sqrt(np.mean(err))
cv = [cv_error(d) for d in range(0, 10)]; print("5-fold CV RMSE by degree 0..9:", np.round(cv, 3)); print("CV picks degree", int(np.argmin(cv)))

# Ridge regression: min |Ac - y|^2 + lam |c|^2  -> (A^T A + lam I) c = A^T y   (ใช้กับดีกรีสูง)
d = 15; Ad = cheb(x_tr, d); print("lambda     train RMSE   test RMSE   |c|")
rows = []
for lam in (0, 1e-6, 1e-4, 1e-2, 1e-1, 1, 10):
    c = np.linalg.solve(Ad.T @ Ad + lam * np.eye(d + 1), Ad.T @ y_tr) if lam > 0 else np.linalg.lstsq(Ad, y_tr, rcond=None)[0]
    rows.append((lam, rmse(Ad @ c, y_tr), rmse(cheb(x_te, d) @ c, y_te), np.linalg.norm(c))); print(f"{lam:8.0e}   {rows[-1][1]:9.4f}   {rows[-1][2]:9.4f}   {rows[-1][3]:8.2f}")

fig, ax = plt.subplots(1, 3, figsize=(12, 3.7))
tt = np.linspace(0, 1, 300)
for d, st in [(1, "C0"), (4, "C2"), (15, "C3")]:
    c = np.linalg.lstsq(cheb(x_tr, d), y_tr, rcond=None)[0]; ax[0].plot(tt, cheb(tt, d) @ c, st, label=f"degree {d}")
ax[0].plot(x_tr, y_tr, "ko", ms=4); ax[0].plot(tt, f(tt), "k:", lw=1); ax[0].set_ylim(-2.2, 2.2); ax[0].legend(fontsize=8); ax[0].set_title("under-fit, good fit, over-fit", fontsize=9)
ax[1].plot(degs, tr, "o-", label="train"); ax[1].plot(degs, te, "s-", label="test"); ax[1].set_yscale("log"); ax[1].axhline(0.25, color="gray", ls=":"); ax[1].set_xlabel("degree"); ax[1].set_ylabel("RMSE"); ax[1].legend(fontsize=8); ax[1].set_title("train error falls; test error is U-shaped", fontsize=9)
ax[2].semilogx([r[0] + 1e-8 for r in rows], [r[2] for r in rows], "s-", label="test"); ax[2].semilogx([r[0] + 1e-8 for r in rows], [r[1] for r in rows], "o-", label="train"); ax[2].set_yscale("log"); ax[2].set_xlabel("ridge lambda"); ax[2].legend(fontsize=8); ax[2].set_title("ridge tames degree 15", fontsize=9)
plt.tight_layout(); plt.show()
