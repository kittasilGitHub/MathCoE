import numpy as np
from scipy.interpolate import CubicSpline, BarycentricInterpolator

# 1) เส้นตรงผ่าน (1, 3), (2, 2) ที่ x = 1.25
print("1) linear interp at 1.25 =", np.interp(1.25, [1, 2], [3, 2]))
# 2) Lagrange ผ่าน (0,1), (1,3), (2,2) ที่ x = 0.5 และ 1.5
xs = np.array([0., 1, 2]); ys = np.array([1., 3, 2]); P = BarycentricInterpolator(xs, ys)
print("2) quadratic through (0,1),(1,3),(2,2): P(0.5) =", float(P(0.5)), " P(1.5) =", float(P(1.5)), " coefficients (c2, c1, c0) =", np.polyfit(xs, ys, 2).round(4))
# 3) ขอบเขตความคลาดเคลื่อน linear interpolation ของ sin บน [0,1] เมื่อ h = 0.05
h = 0.05; print("3) bound =", f"{np.sin(1)*h*h/8:.2e}", " measured =", f"{np.max(np.abs(np.interp(np.linspace(0,1,10001), np.arange(0,1+h/2,h), np.sin(np.arange(0,1+h/2,h))) - np.sin(np.linspace(0,1,10001)))):.2e}")

# 4) Runge: ฟังก์ชัน 1/(1+25x^2) n = 10 และ 16
f = lambda x: 1 / (1 + 25*x**2); t = np.linspace(-1, 1, 4001)
for n in (10, 16):
    xe = np.linspace(-1, 1, n+1); xc = np.cos((2*np.arange(n+1)+1)*np.pi/(2*n+2))
    print(f"4) n={n}: equispaced max err = {np.max(np.abs(BarycentricInterpolator(xe, f(xe))(t) - f(t))):.3f}   Chebyshev = {np.max(np.abs(BarycentricInterpolator(xc, f(xc))(t) - f(t))):.4f}")
# 5) spline error order: sin บน [0, 2pi], h และ h/2
for m in (8, 16, 32):
    xx = np.linspace(0, 2*np.pi, m+1); tt = np.linspace(0, 2*np.pi, 4001); e = np.max(np.abs(CubicSpline(xx, np.sin(xx))(tt) - np.sin(tt)))
    print(f"5) m={m}: spline max error = {e:.2e}", "" if m == 8 else f" ratio to previous = {prev/e:.1f}"); prev = e
# 6) ขั้นบันได: overshoot ของ spline
xm = np.array([0., 1, 2, 3, 4, 5]); ym = np.array([0., 0, 0, 1, 1, 1]); tt = np.linspace(0, 5, 501)
print("6) cubic spline overshoot:", round(float(CubicSpline(xm, ym)(tt).max() - 1), 3), " below zero:", round(float(-CubicSpline(xm, ym)(tt).min()), 3))
# 7) extrapolation: พหุนามดีกรี 3 ที่ผ่านข้อมูลของ sin บน [0, 2] และประเมินที่ x = 3, 4, 6
xi = np.linspace(0, 2, 4); Pn = BarycentricInterpolator(xi, np.sin(xi))
print("7) extrapolated values at x=3,4,6:", np.array([float(Pn(v)) for v in (3, 4, 6)]).round(3), " true:", np.sin([3, 4, 6]).round(3))
# 8) Richardson: D(h) = (f(x+h)-f(x-h))/2h, ขจัด h^2
D = lambda h: (np.exp(1 + h) - np.exp(1 - h)) / (2*h)
r = (4*D(0.05) - D(0.1)) / 3
print(f"8) central h=0.1 err = {abs(D(0.1)-np.e):.2e}, h=0.05 err = {abs(D(0.05)-np.e):.2e}, Richardson err = {abs(r-np.e):.2e}")
