import numpy as np, struct
import matplotlib.pyplot as plt

print(0.1 + 0.2 == 0.3, repr(0.1 + 0.2))
print("isclose:", np.isclose(0.1 + 0.2, 0.3))
print("machine eps float64 =", np.finfo(np.float64).eps, " float32 =", np.finfo(np.float32).eps)

def bits(x):                                 # sign | exponent(11) | mantissa(52)
    b = format(struct.unpack(">Q", struct.pack(">d", x))[0], "064b"); return b[0], b[1:12], b[12:]
s, e, m = bits(0.1); print("0.1  :", s, e, m)
print("exponent field =", int(e, 2), "-> 2^(", int(e, 2) - 1023, ")")
print("exact value stored for 0.1 =", f"{0.1:.30f}")
print("0.5  :", *bits(0.5)); print("0.75 :", *bits(0.75))

# ระยะห่างระหว่างจำนวน float ที่ติดกัน (ULP) เพิ่มตามขนาด
for x in (1.0, 1e3, 1e6, 1e9, 1e15, 1e16):
    print(f"spacing near {x:8.0e} = {np.spacing(x):.3e}   relative = {np.spacing(x)/x:.2e}")
print("2**53 + 1 == 2**53 (float64):", float(2**53) + 1 == float(2**53), "  2**24 + 1 == 2**24 (float32):", np.float32(2**24) + np.float32(1) == np.float32(2**24))

# ขอบเขตของ float64
print("max =", np.finfo(float).max, " min normal =", np.finfo(float).tiny)
print("overflow:", np.float64(1e308) * 10, "  underflow:", 1e-320 * 1e-10, "  nan:", np.float64(0) * np.inf)
print("float32 range max =", np.finfo(np.float32).max, "  1e39 as float32 =", np.float32(1e39))

# ภาพ: ระยะห่างเทียบกับขนาด และ error สัมพัทธ์ของการปัดเลข (sawtooth)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
xs = np.logspace(-5, 15, 400)
ax[0].loglog(xs, np.spacing(xs), label="float64"); ax[0].loglog(xs, np.spacing(xs.astype(np.float32)), label="float32")
ax[0].set_xlabel("x"); ax[0].set_ylabel("spacing between neighbours"); ax[0].legend(); ax[0].set_title("gap grows with magnitude", fontsize=9); ax[0].grid(True, which="both", alpha=.3)
v = np.linspace(1, 16, 4000); rel = np.abs(v.astype(np.float32).astype(np.float64) - v) / v
ax[1].semilogy(v, rel + 1e-20, lw=.5); ax[1].axhline(np.finfo(np.float32).eps / 2, color="r", ls="--", label="eps/2 (float32)")
ax[1].set_ylim(1e-10, 1e-6); ax[1].set_xlabel("x"); ax[1].set_ylabel("relative rounding error"); ax[1].legend(); ax[1].set_title("sawtooth: relative error stays below eps/2", fontsize=9)
plt.tight_layout(); plt.show()
