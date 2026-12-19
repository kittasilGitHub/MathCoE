import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BarycentricInterpolator, CubicSpline

# เซนเซอร์อุณหภูมิ: วัดทุก 2 ชม. ต้องการค่าที่ 5 ชม.
t = np.array([0, 2, 4, 6, 8.]); T = np.array([20, 22, 27, 31, 30.])
print("linear :", np.interp(5, t, T))                  # 29.0
print("poly    :", BarycentricInterpolator(t, T)(5).round(4))
print("spline :", CubicSpline(t, T, bc_type="natural")(5).round(4))

# Lagrange จากสูตรเอง
def lagr(xs, ys, x):
    total = 0.0
    for i in range(len(xs)):
        li = np.prod([(x - xs[j]) / (xs[i] - xs[j]) for j in range(len(xs)) if j != i])
        total += ys[i] * li
    return total
print(np.isclose(lagr(t, T, 5), BarycentricInterpolator(t, T)(5)))    # True

# Runge phenomenon: f(x)=1/(1+25x^2)
f = lambda x: 1 / (1 + 25 * x**2); xx = np.linspace(-1, 1, 400)
for n in (5, 11, 17):
    xs = np.linspace(-1, 1, n)
    err = np.abs(np.polyval(np.polyfit(xs, f(xs), n - 1), xx) - f(xx)).max()
    xc = np.cos(np.pi * (2*np.arange(n) + 1) / (2*n))        # Chebyshev nodes
    errc = np.abs(np.polyval(np.polyfit(xc, f(xc), n - 1), xx) - f(xx)).max()
    print(n, "uniform:", err.round(3), " chebyshev:", errc.round(3))

# Extrapolation อันตราย
tt = np.linspace(0, 12, 100)
plt.plot(tt, np.polyval(np.polyfit(t, T, 4), tt), label="degree-4 poly")
plt.plot(tt, CubicSpline(t, T, bc_type="natural")(tt), "--", label="spline")
plt.plot(t, T, "ko"); plt.axvline(8, color="gray"); plt.legend(); plt.show()
print("poly @12h =", np.polyval(np.polyfit(t, T, 4), 12).round(1))

# Lookup table ใน embedded: sin ด้วย 16 จุด + linear interpolation
lut_x = np.linspace(0, np.pi / 2, 16); lut = np.sin(lut_x)
xs = np.linspace(0, np.pi / 2, 1000)
print("max err =", np.abs(np.interp(xs, lut_x, lut) - np.sin(xs)).max())   # ~1e-3
