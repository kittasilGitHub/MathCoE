import numpy as np

print(0.1 + 0.2 == 0.3, 0.1 + 0.2)                  # False 0.30000000000000004
print(abs((0.1 + 0.2) - 0.3) < 1e-9, np.isclose(0.1 + 0.2, 0.3))
print("machine eps =", np.finfo(float).eps)         # 2.22e-16
print("float32 eps =", np.finfo(np.float32).eps)

# บิตของ float64: sign | exponent(11) | mantissa(52)
import struct
bits = format(struct.unpack(">Q", struct.pack(">d", 0.1))[0], "064b")
print(bits[0], bits[1:12], bits[12:])

# Catastrophic cancellation: (1 - cos x)/x^2 เมื่อ x เล็ก  (ค่าจริง -> 0.5)
for x in (1e-2, 1e-5, 1e-8):
    bad = (1 - np.cos(x)) / x**2
    good = 2 * np.sin(x / 2)**2 / x**2
    print(f"x={x:g}  bad={bad:.10f}  good={good:.10f}")

# ความผิดพลาดจากการตัดปลาย (truncation): e^1 ด้วย Taylor n พจน์
from math import factorial, e
for n in (2, 4, 8, 12):
    approx = sum(1 / factorial(k) for k in range(n))
    print(n, approx, "abs err =", abs(e - approx))

# U-shape: อนุพันธ์เชิงตัวเลข f'(1) ของ sin x  (ค่าจริง cos 1)
hs = 10.0 ** -np.arange(1, 16)
errs = [abs((np.sin(1 + h) - np.sin(1)) / h - np.cos(1)) for h in hs]
best = hs[np.argmin(errs)]; print("best h =", best, " min err =", min(errs))   # ~1e-8

# ลำดับการบวกมีผล
big = np.float32(1e8); small = np.float32(1.0)
print((big + small) - big, (big - big) + small)     # 0.0 1.0
print(sum([0.1] * 10) == 1.0)                       # False
