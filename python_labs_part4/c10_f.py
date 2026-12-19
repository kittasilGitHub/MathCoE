import numpy as np
import matplotlib.pyplot as plt

# กรณีศึกษา: fit พหุนามดีกรี d ด้วย least squares  min |V c - y|   (V = Vandermonde)
# ใช้ข้อมูลไม่มี noise เพื่อให้รู้ค่าจริงของสัมประสิทธิ์ ความผิดพลาดที่เห็นจึงเป็นของวิธีคำนวณล้วนๆ
m = 60; x = np.linspace(0, 1, m)
print("deg  cond(V)     cond(V^T V)   err normal-eq   err QR      err SVD(lstsq)")
rows = []
for d in (2, 4, 6, 8, 10, 12):
    rng = np.random.default_rng(d); c_true = rng.normal(size=d + 1)
    V = np.vander(x, d + 1, increasing=True); y = V @ c_true
    c_ne = np.linalg.solve(V.T @ V, V.T @ y)
    Qm, R = np.linalg.qr(V); c_qr = np.linalg.solve(R, Qm.T @ y)
    c_sv = np.linalg.lstsq(V, y, rcond=None)[0]
    rel = lambda c: np.linalg.norm(c - c_true) / np.linalg.norm(c_true)
    kv, kn = np.linalg.cond(V), np.linalg.cond(V.T @ V); rows.append((d, kv, kn, rel(c_ne), rel(c_qr), rel(c_sv)))
    print(f"{d:3d}  {kv:9.2e}  {kn:11.2e}   {rel(c_ne):10.2e}   {rel(c_qr):9.2e}   {rel(c_sv):9.2e}")
print("cond(V^T V) / cond(V)^2 for degrees 2, 4, 6, 8:", [round(float(r[2] / r[1]**2), 2) for r in rows[:4]], "(beyond 1/eps = 4.5e15 the computed value is no longer reliable)")

# ฐานที่ดีกว่า: Chebyshev/orthogonal basis ทำให้ cond ต่ำมาก
d = 12; t = 2 * x - 1; Vc = np.polynomial.chebyshev.chebvander(t, d)
print(f"degree 12: cond(monomial V) = {np.linalg.cond(np.vander(x, 13, increasing=True)):.1e}   cond(Chebyshev basis) = {np.linalg.cond(Vc):.1f}")
# ผลต่อการทำนาย: ข้อมูลมี noise 1e-3 ที่ดีกรี 10
rng = np.random.default_rng(0); yy = np.sin(2*np.pi*x) + rng.normal(0, 1e-3, m); V10 = np.vander(x, 11, increasing=True)
c1 = np.linalg.solve(V10.T @ V10, V10.T @ yy); c2 = np.linalg.lstsq(V10, yy, rcond=None)[0]
print("RMS misfit  normal equations:", f"{np.sqrt(np.mean((V10 @ c1 - yy)**2)):.2e}", "  lstsq:", f"{np.sqrt(np.mean((V10 @ c2 - yy)**2)):.2e}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ds = [r[0] for r in rows]
ax[0].semilogy(ds, [r[1] for r in rows], "o-", label="cond(V)"); ax[0].semilogy(ds, [r[2] for r in rows], "s-", label="cond(V^T V) = cond(V)^2")
ax[0].axhline(1/np.finfo(float).eps, color="k", ls=":"); ax[0].text(2.1, 3e15, "1/eps", fontsize=8); ax[0].set_xlabel("polynomial degree"); ax[0].legend(fontsize=8); ax[0].grid(True, which="both", alpha=.3); ax[0].set_title("squaring the condition number", fontsize=9)
ax[1].semilogy(ds, [r[3] for r in rows], "o-", label="normal equations"); ax[1].semilogy(ds, [r[4] for r in rows], "s-", label="QR"); ax[1].semilogy(ds, [r[5] for r in rows], "^-", label="SVD (lstsq)")
ax[1].set_xlabel("polynomial degree"); ax[1].set_ylabel("relative error of coefficients"); ax[1].legend(fontsize=8); ax[1].grid(True, which="both", alpha=.3); ax[1].set_title("accuracy of three methods", fontsize=9)
plt.tight_layout(); plt.show()
