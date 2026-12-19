import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.signal import resample

# --- ส่วนที่ 1: เพิ่มอัตราสุ่มของสัญญาณเสียง 8 kHz -> 32 kHz ---
fs_low, up = 8000, 4; T = 0.02
t_low = np.arange(0, T, 1 / fs_low); t_hi = np.arange(0, T, 1 / (fs_low * up))
sig = lambda t: np.sin(2*np.pi*440*t) + 0.5*np.sin(2*np.pi*1210*t) + 0.25*np.sin(2*np.pi*2300*t)   # ความถี่สูงสุด 2300 Hz < 4000 (Nyquist)
x_low = sig(t_low); truth = sig(t_hi)
from scipy.interpolate import CubicSpline
rms = lambda e: np.sqrt(np.mean(e**2))
inner = slice(20, -20)                                    # ตัดขอบเพื่อไม่ให้ผลของปลายสัญญาณมาปน
res = {"zero-order hold": x_low[np.minimum((t_hi * fs_low).astype(int), len(x_low) - 1)],
       "linear": np.interp(t_hi, t_low, x_low),
       "cubic spline": CubicSpline(t_low, x_low)(t_hi),
       "FFT/sinc (scipy.resample)": resample(x_low, len(x_low) * up)}
print("audio upsampling RMS error vs true signal (signal RMS = %.3f):" % rms(truth))
for k, v in res.items(): print(f"  {k:27s} {rms((v - truth)[inner]):.4f}")

# --- ส่วนที่ 2: ขยายภาพ 4 เท่า ---
def make_image(kind, n=128):
    y, x = np.mgrid[0:n, 0:n] / n
    if kind == "smooth": return 0.5 + 0.3*np.sin(6*x) * np.cos(5*y) + 0.2*np.exp(-((x - .5)**2 + (y - .5)**2) / 0.05)
    img = np.zeros((n, n)); img[(x - .5)**2 + (y - .5)**2 < 0.1] = 1.0; img[:, : n // 5] = 0.3; img[n // 2:, n // 2:] += 0.2     # ขอบคม
    return img
def psnr(a, b): return 10 * np.log10(1.0 / np.mean((a - b)**2))
print("image 4x upscaling PSNR (dB) of 32x32 -> 128x128 (block-averaged to make the small image):")
out = {}
for kind in ("smooth", "edges"):
    big = make_image(kind); small = big.reshape(32, 4, 32, 4).mean(axis=(1, 3))
    row = {}
    for name, order in (("nearest", 0), ("bilinear", 1), ("bicubic spline", 3)):
        up_img = ndimage.zoom(small, 4, order=order, mode="nearest"); row[name] = (psnr(up_img, big), up_img)
    out[kind] = (big, small, row)
    print(f"  {kind:7s}", "  ".join(f"{n}: {v[0]:.1f}" for n, v in row.items()))

fig, ax = plt.subplots(1, 3, figsize=(12, 3.7))
tt = (t_hi < 0.004)
ax[0].plot(t_hi[tt] * 1000, truth[tt], "k", lw=1.5, label="true"); ax[0].plot(t_low[t_low < 0.004] * 1000, x_low[t_low < 0.004], "ko", ms=4)
for k in ("linear", "cubic spline"): ax[0].plot(t_hi[tt] * 1000, res[k][tt], label=k)
ax[0].set_xlabel("ms"); ax[0].legend(fontsize=7); ax[0].set_title("4x upsampling of an 8 kHz signal", fontsize=9)
for a, (kind, name) in zip(ax[1:], [("edges", "nearest"), ("edges", "bicubic spline")]):
    a.imshow(out[kind][2][name][1][20:80, 20:80], cmap="gray", vmin=0, vmax=1.2); a.set_title(f"edges image, {name}: {out[kind][2][name][0]:.1f} dB", fontsize=9); a.axis("off")
plt.tight_layout(); plt.show()
