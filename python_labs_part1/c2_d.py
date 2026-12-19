import numpy as np
import cmath
import matplotlib.pyplot as plt

# Python ใช้ j แทน i  และมี complex เป็นชนิดข้อมูลในตัว
z1, z2 = 3 + 4j, 1 - 2j
print("z1 + z2 =", z1 + z2)
print("z1 * z2 =", z1 * z2)                 # (3+4j)(1-2j) = 3 -6j +4j -8j² = 11 - 2j
print("z1 / z2 =", z1 / z2)                 # ต้องคูณคอนจูเกตของตัวหาร
print("|z1|, arg z1 =", abs(z1), round(np.degrees(cmath.phase(z1)), 2), "°")
print("conj(z1) =", z1.conjugate(), "   z1*conj(z1) =", z1 * z1.conjugate(), "= |z1|²")

# คูณ = คูณขนาด + บวกมุม
r1, a1 = cmath.polar(z1); r2, a2 = cmath.polar(z2)
print("|z1 z2| =", round(abs(z1 * z2), 4), " |z1||z2| =", round(r1 * r2, 4))
print("arg(z1 z2) =", round(np.degrees(cmath.phase(z1 * z2)), 2), "°  arg z1 + arg z2 =", round(np.degrees(a1 + a2), 2), "°")

# คูณด้วย j = หมุน 90°;  (1 + j)^8 = 16
print("j * (3+4j) =", 1j * (3 + 4j))
print("(1+j)^8 =", (1 + 1j)**8, "   polar:", cmath.polar(1 + 1j))
print("e^{jπ} + 1 =", np.exp(1j * np.pi) + 1, "  (ควรเป็น 0 ถ้าไม่มีความคลาดเคลื่อน)")
print("cube roots of 8:", np.round(8 ** (1/3) * np.exp(2j * np.pi * np.arange(3) / 3), 4))

# วงโคจรของ w^k เมื่อ w = 0.9∠30° (= 0.9·e^{jπ/6}): หมุน 30° และหดลง 10% ต่อก้าว
w = 0.9 * cmath.exp(1j * np.pi / 6)
traj = np.array([w**k for k in range(25)])

fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
ax = axs[0]
for z, name, c in [(z1, "z1", "C0"), (z2, "z2", "C1"), (z1 * z2, "z1·z2", "C2"), (z1.conjugate(), "conj z1", "C3")]:
    ax.annotate("", xy=(z.real, z.imag), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=c, lw=2))
    ax.text(z.real + 0.3, z.imag + 0.3, f"{name} = {z.real:.0f}{z.imag:+.0f}j", color=c)
ax.axhline(0, color="k", lw=.6); ax.axvline(0, color="k", lw=.6)
ax.set_xlim(-3, 14); ax.set_ylim(-6, 6); ax.set_aspect("equal"); ax.grid(alpha=.3)
ax.set_xlabel("Re"); ax.set_ylabel("Im"); ax.set_title("Argand diagram")
ax = axs[1]
ax.plot(traj.real, traj.imag, "o-", ms=4)
ax.plot(1, 0, "k*", ms=10); ax.set_aspect("equal"); ax.grid(alpha=.3)
ax.set_xlabel("Re"); ax.set_ylabel("Im"); ax.set_title("w^k with w = 0.9∠30°  (rotate 30°, shrink 10%)")
plt.tight_layout(); plt.show()
