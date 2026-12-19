import numpy as np

def eig(M):                                   # np.linalg.eig แต่ตัดส่วนจินตภาพทิ้งเมื่อค่าเฉพาะเป็นจำนวนจริง
    w, V = np.linalg.eig(M)
    return (w.real, V.real) if np.all(np.abs(w.imag) < 1e-12) else (w, V)
import matplotlib.pyplot as plt

A = np.array([[2., 1.], [1., 2.]])
w, V = eig(A)
print("eigenvalues:", w, "\neigenvectors (columns):\n", V.round(4))
print("poly coefficients of det(A - lambda I):", np.poly(A), " (lambda^2 - 4 lambda + 3)")
print("trace =", np.trace(A), "= sum of eigenvalues", w.sum(), "   det =", round(np.linalg.det(A), 6), "= product", np.prod(w))
for k in range(2): print(f"A v{k} = lambda v{k}:", np.allclose(A @ V[:, k], w[k] * V[:, k]))

# เมทริกซ์ไม่สมมาตร: เวกเตอร์เฉพาะไม่ตั้งฉากกัน
N = np.array([[4., 1.], [2., 3.]])
wn, Vn = eig(N)
print("\nnon-symmetric N eigenvalues:", wn, " v1.v2 =", round(Vn[:, 0] @ Vn[:, 1], 4), "(not 0)")
print("symmetric A: v1.v2 =", round(V[:, 0] @ V[:, 1], 10))

# การหมุนไม่มีทิศที่คงที่ -> ค่าเฉพาะเป็นจำนวนเชิงซ้อน
Rt = np.array([[0., -1.], [1., 0.]])
print("rotation by 90 deg: eigenvalues =", np.linalg.eigvals(Rt))

# แยกส่วน A = V diag(lambda) V^-1  ทำให้ยกกำลังง่าย
A10 = V @ np.diag(w**10) @ np.linalg.inv(V)
print("A^10 via eigen == matrix_power:", np.allclose(A10, np.linalg.matrix_power(A, 10)), " A^10 =\n", A10.round(1))

t = np.linspace(0, 2 * np.pi, 200); circ = np.vstack([np.cos(t), np.sin(t)])
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
ax[0].plot(*circ, "C0", label="unit circle"); ax[0].plot(*(A @ circ), "C1", label="A x (ellipse)")
for k, c in enumerate(("C2", "C3")):
    ax[0].annotate("", xy=V[:, k] * w[k], xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=c, lw=2))
    ax[0].text(*(V[:, k] * w[k] * 1.12), f"lambda={w[k]:.0f}", color=c)
ax[0].set_aspect("equal"); ax[0].grid(True); ax[0].legend(fontsize=7, loc="lower right"); ax[0].set_title("A stretches along its eigenvectors")
for ang in np.radians(np.arange(0, 360, 20)):
    x = np.array([np.cos(ang), np.sin(ang)]); y = A @ x
    ax[1].plot([x[0], y[0]], [x[1], y[1]], color="lightgray", lw=0.8)
    ax[1].plot(*x, "C0.", ms=4); ax[1].plot(*y, "C1.", ms=4)
ax[1].set_aspect("equal"); ax[1].grid(True); ax[1].set_title("x (blue) -> A x (orange): most directions rotate", fontsize=9)
plt.tight_layout(); plt.show()
