import numpy as np
import matplotlib.pyplot as plt

# 1) (1 - cos x) / x^2  -> 0.5 เมื่อ x -> 0
print("x          naive          stable(2 sin^2(x/2)/x^2)")
for x in (1e-2, 1e-4, 1e-6, 1e-8, 1e-9):
    bad = (1 - np.cos(x)) / x**2; good = 2 * np.sin(x / 2)**2 / x**2
    print(f"{x:8.0e}  {bad:.10f}  {good:.10f}")

# 2) สมการกำลังสอง x^2 - 1e8 x + 1 = 0 : รากจริง ~ 1e8 และ ~ 1e-8
a, b, c = 1.0, -1e8, 1.0
d = np.sqrt(b*b - 4*a*c)
naive = ((-b + d) / (2*a), (-b - d) / (2*a))
q = -0.5 * (b + np.sign(b) * d); stable = (q / a, c / q)
print("naive  roots:", tuple(float(r) for r in naive))
print("stable roots:", tuple(float(r) for r in stable))
print("small root rel error  naive:", abs(naive[1] - 1e-8) / 1e-8, " stable:", abs(stable[1] - 1e-8) / 1e-8)

# 3) sqrt(x+1) - sqrt(x) เมื่อ x ใหญ่
for x in (1e4, 1e8, 1e12, 1e15):
    bad = np.sqrt(x + 1) - np.sqrt(x); good = 1 / (np.sqrt(x + 1) + np.sqrt(x))
    print(f"x={x:7.0e}  naive={bad:.6e}  stable={good:.6e}  rel err naive={abs(bad - good) / good:.1e}")

# 4) ความแปรปรวน: สูตรผลรวมกำลังสองรอบเดียว vs สองรอบ (เมื่อค่าเฉลี่ยใหญ่เทียบกับการกระจาย)
rng = np.random.default_rng(0)
base = rng.normal(0, 1, 100000)                     # ความแปรปรวนจริง ~ 1
print("offset   true var   one-pass(E[x^2]-E[x]^2)   two-pass")
res = []
for off in (0, 1e3, 1e6, 1e8, 1e9):
    x = base + off
    one = np.mean(x**2) - np.mean(x)**2; two = np.mean((x - np.mean(x))**2)
    res.append((off, one, two)); print(f"{off:7.0e}  {np.var(base):.5f}   {one:20.5f}   {two:.5f}")
# Welford (online)
n = 0; mean = 0.0; M2 = 0.0
for v in base + 1e9:
    n += 1; dlt = v - mean; mean += dlt / n; M2 += dlt * (v - mean)
print("Welford at offset 1e9:", round(M2 / n, 5))

fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
xs = np.logspace(-9, 0, 200)
ax[0].semilogx(xs, (1 - np.cos(xs)) / xs**2, ".", ms=3, label="naive"); ax[0].semilogx(xs, 2*np.sin(xs/2)**2 / xs**2, label="stable"); ax[0].legend(); ax[0].set_ylim(-0.1, 1.1); ax[0].set_xlabel("x"); ax[0].set_title("(1-cos x)/x^2 collapses to 0", fontsize=9)
xx = np.logspace(2, 16, 100); badv = np.sqrt(xx + 1) - np.sqrt(xx); goodv = 1/(np.sqrt(xx + 1) + np.sqrt(xx))
ax[1].loglog(xx, np.abs(badv - goodv) / goodv + 1e-17); ax[1].set_xlabel("x"); ax[1].set_ylabel("relative error of naive"); ax[1].set_title("sqrt(x+1) - sqrt(x)", fontsize=9); ax[1].grid(True, which="both", alpha=.3)
offs = [r[0] for r in res[1:]]; ax[2].loglog(offs, [abs(r[1] - 1) + 1e-16 for r in res[1:]], "o-", label="one-pass"); ax[2].loglog(offs, [abs(r[2] - 1) + 1e-16 for r in res[1:]], "s-", label="two-pass")
ax[2].set_xlabel("offset added to data"); ax[2].set_ylabel("|variance error|"); ax[2].legend(); ax[2].set_title("variance with large mean", fontsize=9); ax[2].grid(True, which="both", alpha=.3)
plt.tight_layout(); plt.show()
