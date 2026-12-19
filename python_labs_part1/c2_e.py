import numpy as np
import cmath
import matplotlib.pyplot as plt

# phasor ของ A cos(ωt + φ) คือจำนวนเชิงซ้อน A·e^{jφ}   (ความถี่เดียวกันจึงบวกกันได้ตรงๆ)
def phasor(A, phi_deg):
    return A * cmath.exp(1j * np.radians(phi_deg))

def describe(z):
    return abs(z), np.degrees(cmath.phase(z))

# ตัวอย่าง 1: 3cos(ωt) + 4cos(ωt + 90°)
z = phasor(3, 0) + phasor(4, 90)
print("sum 1: A = %.4f, phase = %.2f°" % describe(z))            # 5.0, 53.13°

# ตัวอย่าง 2: 2cos(ωt − 30°) + 3cos(ωt + 60°)  (ต่างเฟสกัน 90° -> A = sqrt(2²+3²))
z2 = phasor(2, -30) + phasor(3, 60)
print("sum 2: A = %.4f, phase = %.2f°  (sqrt(13) = %.4f)" % (*describe(z2), np.sqrt(13)))

# ตัวอย่าง 3: เฟสตรงกันข้าม 2cos(ωt) + 2cos(ωt + 180°) = 0  (noise cancelling)
print("sum 3: |z| =", round(abs(phasor(2, 0) + phasor(2, 180)), 12))

# ตรวจด้วยการจำลองในโดเมนเวลา
wt = np.linspace(0, 2 * np.pi, 2000)
s2 = 2 * np.cos(wt - np.radians(30)) + 3 * np.cos(wt + np.radians(60))
A, ph = describe(z2)
fit = A * np.cos(wt + np.radians(ph))
print("max |simulation − phasor result| =", np.abs(s2 - fit).max().round(12))

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axs[0]
a, b = phasor(2, -30), phasor(3, 60)
ax.annotate("", xy=(a.real, a.imag), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="C0", lw=2))
ax.annotate("", xy=(a.real + b.real, a.imag + b.imag), xytext=(a.real, a.imag), arrowprops=dict(arrowstyle="->", color="C1", lw=2))
ax.annotate("", xy=(z2.real, z2.imag), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="C3", lw=2.5))
ax.text(a.real, a.imag - 0.4, "2∠−30°", color="C0"); ax.text(a.real + b.real / 2 + 0.15, a.imag + b.imag / 2 - 0.35, "3∠60°", color="C1")
ax.text(z2.real - 2.0, z2.imag + 0.1, f"sum = {A:.2f}∠{ph:.1f}°", color="C3")
ax.set_xlim(-0.5, 4); ax.set_ylim(-1.5, 3.5); ax.set_aspect("equal"); ax.grid(alpha=.3)
ax.set_title("Phasor addition (head-to-tail)")
ax = axs[1]
ax.plot(np.degrees(wt), 2 * np.cos(wt - np.radians(30)), label="2cos(ωt−30°)")
ax.plot(np.degrees(wt), 3 * np.cos(wt + np.radians(60)), label="3cos(ωt+60°)")
ax.plot(np.degrees(wt), s2, "k", lw=2.5, label=f"sum = {A:.2f}cos(ωt+{ph:.1f}°)")
ax.set_xlabel("ωt (degrees)"); ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=.3)
ax.set_title("Time domain")
plt.tight_layout(); plt.show()
