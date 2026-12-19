import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

# กรณีศึกษา: ตารางสอบเทียบเทอร์มิสเตอร์  R(T) = R0 exp(B (1/T - 1/T0))  (T เป็นเคลวิน)
R0, T0, Bc = 10000.0, 298.15, 3950.0
R_of_T = lambda Tc: R0 * np.exp(Bc * (1 / (Tc + 273.15) - 1 / T0))
T_cal = np.arange(20, 81, 10.0); R_cal = R_of_T(T_cal)             # สอบเทียบ 7 จุด ช่วง 20-80 C
print("R(T) at calibration points:", R_cal.round(0))

# แบบจำลองที่ 1: พหุนามดีกรี 6 ของ T -> R (interpolate); แบบจำลองที่ 2: สปไลน์; แบบจำลองที่ 3: เส้นตรง  ln R = a + b/T (ตามฟิสิกส์)
poly = np.polynomial.Polynomial.fit(T_cal, R_cal, 6); spl = CubicSpline(T_cal, R_cal)
lin = np.polyfit(1 / (T_cal + 273.15), np.log(R_cal), 1); model = lambda Tc: np.exp(np.polyval(lin, 1 / (Tc + 273.15)))
print("physics-based line fit: B =", round(float(lin[0]), 1), "(true 3950),  max residual inside range =", f"{np.max(np.abs(np.polyval(lin, 1/(T_cal+273.15)) - np.log(R_cal))):.1e}")
print("   T(C)   true R      poly(deg 6)  err%     spline  err%      physics  err%")
for Tc in (25, 55, 75, 85, 95, 110, 130, 10, 0, -20):
    true = R_of_T(Tc); p = float(poly(Tc)); s = float(spl(Tc)); m = float(model(Tc)); tag = "inside " if 20 <= Tc <= 80 else "outside"
    print(f"{Tc:6d} {true:9.1f}   {p:11.1f} {100*abs(p-true)/true:7.2f}  {s:9.1f} {100*abs(s-true)/true:7.2f}  {m:9.1f} {100*abs(m-true)/true:7.3f}  {tag}")
# ผลต่ออุณหภูมิที่ประมาณ: ถ้าอ่านค่า R แล้วคำนวณ T กลับ ความผิดพลาดของ R เล็กน้อยกลายเป็น T ผิดกี่องศา
print("sensitivity dR/dT at 25 C =", round(float((R_of_T(25.1) - R_of_T(24.9)) / 0.2), 1), "ohm per degree; at 100 C =", round(float((R_of_T(100.1) - R_of_T(99.9)) / 0.2), 1), "ohm per degree")

# Richardson extrapolation: ประมาณขีดจำกัด h -> 0 ของ D(h) = (sin(1+h)-sin(1-h))/(2h) (ดูบทที่ 9)
D = lambda h: (np.sin(1 + h) - np.sin(1 - h)) / (2 * h)
h = 0.4; R1 = D(h); R2 = D(h / 2); R3 = D(h / 4); rich1 = [(4 * D(h / 2**(k + 1)) - D(h / 2**k)) / 3 for k in range(2)]; rich2 = (16 * rich1[1] - rich1[0]) / 15
print(f"Richardson for f'(1)=cos(1)={np.cos(1):.10f}: D(h)={R1:.8f}, D(h/2)={R2:.8f}, 1 step={rich1[1]:.10f}, 2 steps={rich2:.12f}  (err {abs(rich2-np.cos(1)):.1e})")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
tt = np.linspace(-20, 130, 400)
for name, y, st in [("polynomial deg 6", poly(tt), "-"), ("cubic spline", spl(tt), "-"), ("physics: ln R linear in 1/T", model(tt), "--")]: ax[0].plot(tt, y, st, label=name)
ax[0].plot(tt, R_of_T(tt), "k:", lw=2, label="true"); ax[0].plot(T_cal, R_cal, "ko"); ax[0].axvspan(20, 80, color="gray", alpha=.12); ax[0].set_ylim(0, 40000); ax[0].set_xlabel("temperature (C)"); ax[0].set_ylabel("resistance (ohm)"); ax[0].legend(fontsize=7); ax[0].set_title("fit inside (shaded) and extrapolation outside", fontsize=9)
for name, y in [("polynomial deg 6", poly(tt)), ("cubic spline", spl(tt)), ("physics", model(tt))]: ax[1].semilogy(tt, np.abs(y - R_of_T(tt)) / R_of_T(tt) + 1e-16, label=name)
ax[1].axvspan(20, 80, color="gray", alpha=.12); ax[1].set_xlabel("temperature (C)"); ax[1].set_ylabel("relative error"); ax[1].legend(fontsize=8); ax[1].grid(True, which="both", alpha=.3); ax[1].set_title("error explodes outside the data range", fontsize=9)
plt.tight_layout(); plt.show()
