import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline, PchipInterpolator

f = lambda x: np.sin(2 * x) + 0.3 * x
t = np.linspace(0, 3, 6001)
print("  h        linear err   spline err    PCHIP err")
H, EL, ES, EP = [], [], [], []
for m in (5, 10, 20, 40, 80):
    xs = np.linspace(0, 3, m + 1); h = 3 / m
    el = np.max(np.abs(np.interp(t, xs, f(xs)) - f(t)))
    es = np.max(np.abs(CubicSpline(xs, f(xs), bc_type="not-a-knot")(t) - f(t)))
    ep = np.max(np.abs(PchipInterpolator(xs, f(xs))(t) - f(t)))
    H.append(h); EL.append(el); ES.append(es); EP.append(ep); print(f"{h:7.4f}   {el:10.2e}   {es:10.2e}   {ep:10.2e}")
sl = lambda E: np.polyfit(np.log(H), np.log(E), 1)[0]
print(f"measured convergence order: linear {sl(EL):.2f}  (theory 2),  cubic spline {sl(ES):.2f}  (theory 4),  PCHIP {sl(EP):.2f}  (theory ~3 or less)")

# สมบัติของสปไลน์ : ผ่านจุด + ต่อเนื่อง f, f', f'' ที่รอยต่อ
xs = np.array([0., 1, 2, 3, 4]); ys = np.array([0., 1, 0, 1, 0]); cs = CubicSpline(xs, ys, bc_type="natural")
print("natural spline: S''(0) =", round(float(cs(0, 2)), 6), " S''(4) =", round(float(cs(4, 2)), 6))
print("continuity at x=2: S' left/right =", round(float(cs(2 - 1e-12, 1)), 6), round(float(cs(2 + 1e-12, 1)), 6), "  S'' left/right =", round(float(cs(2 - 1e-12, 2)), 6), round(float(cs(2 + 1e-12, 2)), 6))
print("natural spline values at 0.5, 1.5, 2.5, 3.5:", cs([0.5, 1.5, 2.5, 3.5]).round(4))

# ข้อมูลที่เพิ่มขึ้นอย่างเดียว (monotone): spline overshoot, PCHIP ไม่
xm = np.array([0., 1, 2, 3, 4, 5]); ym = np.array([0., 0, 0, 1, 1, 1])      # ขั้นบันได (เช่น สถานะ on/off)
cs2 = CubicSpline(xm, ym); pc = PchipInterpolator(xm, ym); tt = np.linspace(0, 5, 501)
print(f"step data: spline range = [{cs2(tt).min():.3f}, {cs2(tt).max():.3f}]   PCHIP range = [{pc(tt).min():.3f}, {pc(tt).max():.3f}]")
# ความเร็วในการประเมิน: spline เก็บสัมประสิทธิ์ ต่อชิ้นใช้ O(log m) ต่อจุด
print("number of cubic pieces for 81 nodes:", len(CubicSpline(np.linspace(0, 3, 81), f(np.linspace(0, 3, 81))).x) - 1)

fig, ax = plt.subplots(1, 3, figsize=(12, 3.7))
ax[0].loglog(H, EL, "o-", label="linear"); ax[0].loglog(H, ES, "s-", label="cubic spline"); ax[0].loglog(H, EP, "^-", label="PCHIP")
ax[0].loglog(H, 0.5 * np.array(H)**2, "k:", lw=.8); ax[0].loglog(H, 0.02 * np.array(H)**4, "k:", lw=.8); ax[0].set_xlabel("spacing h"); ax[0].set_ylabel("max error"); ax[0].legend(fontsize=8); ax[0].grid(True, which="both", alpha=.3); ax[0].set_title("convergence orders: slopes 2 and 4", fontsize=9); ax[0].tick_params(which="minor", labelbottom=False)
tt2 = np.linspace(0, 4, 400); ax[1].plot(tt2, CubicSpline(xs, ys, bc_type="natural")(tt2), label="natural cubic spline"); ax[1].plot(tt2, np.interp(tt2, xs, ys), "--", label="linear"); ax[1].plot(xs, ys, "ko"); ax[1].legend(fontsize=8); ax[1].set_title("spline is smooth (C2) at the knots", fontsize=9); ax[1].grid(alpha=.3)
ax[2].plot(tt, cs2(tt), label="cubic spline (overshoots)"); ax[2].plot(tt, pc(tt), label="PCHIP (monotone)"); ax[2].plot(xm, ym, "ko"); ax[2].legend(fontsize=8); ax[2].set_title("step data", fontsize=9); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.show()
