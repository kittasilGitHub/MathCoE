import numpy as np

def eig(M):                                   # np.linalg.eig แต่ตัดส่วนจินตภาพทิ้งเมื่อค่าเฉพาะเป็นจำนวนจริง
    w, V = np.linalg.eig(M)
    return (w.real, V.real) if np.all(np.abs(w.imag) < 1e-12) else (w, V)
import matplotlib.pyplot as plt

states = ["sunny", "cloudy", "rainy"]
P = np.array([[0.80, 0.15, 0.05],       # แถว = วันนี้, คอลัมน์ = พรุ่งนี้ (แต่ละแถวรวมเป็น 1)
              [0.40, 0.40, 0.20],
              [0.20, 0.30, 0.50]])
print("rows sum to 1:", np.allclose(P.sum(1), 1))

# stationary distribution: pi P = pi  คือเวกเตอร์เฉพาะของ P^T ที่ค่าเฉพาะ 1
w, V = eig(P.T)
k = np.argmax(w.real); pi = V[:, k].real; pi = pi / pi.sum()
print("eigenvalues of P:", np.sort(np.abs(w))[::-1].round(4))
print("stationary pi =", {k: round(float(v), 4) for k, v in zip(states, pi)}, " pi P == pi:", np.allclose(pi @ P, pi))

# เริ่มจากวันแดดหรือวันฝน แล้วดูการลู่เข้า
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for start, c in ((0, "C0"), (2, "C3")):
    x = np.zeros(3); x[start] = 1; hist = [x]
    for _ in range(15): x = x @ P; hist.append(x)
    hist = np.array(hist)
    for j, ls in enumerate(("-", "--", ":")): ax[0].plot(hist[:, j], c, ls=ls)
    if start == 0:
        err = np.linalg.norm(hist - pi, axis=1)
        print("start sunny: error after 1, 5, 10 days:", err[[1, 5, 10]].round(5))
ax[0].set_xlabel("day"); ax[0].set_ylabel("probability"); ax[0].set_title("blue: start sunny, red: start rainy\n(solid sunny, dashed cloudy, dotted rainy)", fontsize=8)
ax[0].grid(True)
lam2 = np.sort(np.abs(w))[::-1][1]
ax[1].semilogy(err, "o-", label="error"); ax[1].semilogy(err[1] * lam2**(np.arange(16) - 1), "k--", label=f"|lambda2|^k = {lam2:.3f}^k")
ax[1].set_xlabel("day"); ax[1].legend(); ax[1].grid(True); ax[1].set_title("convergence rate = second eigenvalue")
plt.tight_layout(); plt.show()

# กรณี 2 สถานะ: แดดต่อ 0.9, ฝนต่อ 0.5
P2 = np.array([[0.9, 0.1], [0.5, 0.5]])
w2, V2 = eig(P2.T); p2 = V2[:, np.argmax(w2.real)].real; p2 /= p2.sum()
print("2-state stationary =", p2.round(4), " (5/6, 1/6) =", (round(5 / 6, 4), round(1 / 6, 4)), " eigenvalues:", np.sort(w2.real)[::-1])
