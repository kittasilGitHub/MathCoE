import numpy as np
import matplotlib.pyplot as plt

# กรณีศึกษา: วงจร RLC อนุกรม  R = 50 Ω, L = 10 mH, C = 10 µF, แหล่งจ่าย v(t) = 10 cos(ωt)
R, L, C, V = 50.0, 10e-3, 10e-6, 10.0

def impedance(f):
    w = 2 * np.pi * f
    return R + 1j * (w * L - 1 / (w * C))     # Z = R + jωL + 1/(jωC)

# ที่ 1 kHz
f0 = 1000.0
Z = impedance(f0)
I = V / Z
print(f"f = {f0:.0f} Hz: ωL = {2*np.pi*f0*L:.2f} Ω, 1/ωC = {1/(2*np.pi*f0*C):.2f} Ω")
print(f"Z = {Z.real:.2f} + j{Z.imag:.2f} Ω  |Z| = {abs(Z):.2f} Ω  arg Z = {np.degrees(np.angle(Z)):.2f}°")
print(f"I = {abs(I)*1000:.2f} mA at phase {np.degrees(np.angle(I)):.2f}°   (กระแสล้าหลังแรงดัน)")

# ความถี่เรโซแนนซ์: ωL = 1/(ωC)  ->  f_r = 1/(2π sqrt(LC))
fr = 1 / (2 * np.pi * np.sqrt(L * C))
print(f"resonance f_r = {fr:.1f} Hz,  |Z| at f_r = {abs(impedance(fr)):.1f} Ω (= R),  I_max = {V/R*1000:.0f} mA")

# กวาดความถี่
f = np.logspace(1.5, 4, 600)
Zs = impedance(f)
Imag = V / np.abs(Zs)
phase = np.degrees(np.angle(Zs))
print("I at 100 Hz, f_r, 5 kHz (mA):", [round(float(V / abs(impedance(x)) * 1000), 1) for x in (100, fr, 5000)])

fig, axs = plt.subplots(2, 1, figsize=(7, 5.4), sharex=True)
axs[0].semilogx(f, Imag * 1000); axs[0].axvline(fr, color="r", ls="--")
axs[0].set_ylabel("|I| (mA)"); axs[0].set_title("Series RLC: current magnitude and impedance phase"); axs[0].grid(alpha=.3)
axs[0].text(fr * 1.1, 20, f"f_r = {fr:.0f} Hz", color="r")
axs[1].semilogx(f, phase); axs[1].axvline(fr, color="r", ls="--"); axs[1].axhline(0, color="k", lw=.6)
axs[1].set_ylabel("arg Z (deg)"); axs[1].set_xlabel("f (Hz)"); axs[1].grid(alpha=.3)
plt.tight_layout(); plt.show()
