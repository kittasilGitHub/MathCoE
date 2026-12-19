import numpy as np
import matplotlib.pyplot as plt

# รากที่ N ของ 1:  w_k = e^{j 2π k / N},  k = 0..N-1  แบ่งวงกลมหนึ่งหน่วยเป็น N ส่วนเท่ากัน
N = 8
roots = np.exp(2j * np.pi * np.arange(N) / N)
print("roots^8 all = 1 ?        ", np.allclose(roots**N, 1))
print("sum of roots            =", np.round(abs(roots.sum()), 12))     # รวมเป็น 0
print("w_1 ^ 3 equals w_3 ?     ", np.isclose(roots[1]**3, roots[3]))

# สร้างเมทริกซ์ DFT:  W[k, n] = w^(-kn)  แล้ว X = W @ x
def dft_matrix(N):
    n = np.arange(N)
    return np.exp(-2j * np.pi * np.outer(n, n) / N)

# สัญญาณตัวอย่าง: โทน 50 Hz (แอมพลิจูด 1.0) + โทน 120 Hz (แอมพลิจูด 0.5) สุ่มตัวอย่างที่ 1 kHz
fs, M = 1000, 1000
t = np.arange(M) / fs
rng = np.random.default_rng(0)
x = 1.0 * np.cos(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 120 * t) + 0.1 * rng.normal(size=M)

X = dft_matrix(M) @ x
print("matches np.fft.fft ?      ", np.allclose(X, np.fft.fft(x)))
amp = 2 * np.abs(X[: M // 2]) / M                 # แอมพลิจูดของแต่ละความถี่ (bin ละ 1 Hz)
peaks = np.argsort(amp)[-2:][::-1]
for k in peaks:
    print(f"peak at {k:>3d} Hz   amplitude = {amp[k]:.3f}")
print("operations  DFT matrix ~ N² =", M**2, "   FFT ~ N log2 N =", int(M * np.log2(M)))

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
ax = axs[0]
th = np.linspace(0, 2 * np.pi, 400); ax.plot(np.cos(th), np.sin(th), color="0.8")
ax.plot(roots.real, roots.imag, "o", ms=8)
for k, w in enumerate(roots):
    ax.text(1.2 * w.real, 1.2 * w.imag, f"w{k}", ha="center", va="center")
ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5); ax.set_aspect("equal"); ax.set_title("8th roots of unity"); ax.grid(alpha=.3)
ax = axs[1]
ax.plot(np.arange(M // 2), amp); ax.set_xlim(0, 250)
ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("amplitude"); ax.set_title("DFT spectrum: peaks at 50 Hz and 120 Hz")
plt.tight_layout(); plt.show()
