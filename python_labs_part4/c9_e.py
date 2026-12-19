import numpy as np, math
import matplotlib.pyplot as plt

# บวก 0.1 จำนวน 1,000,000 ครั้ง (ค่าจริง 100000.0)
N = 1_000_000
xs = np.full(N, 0.1)
naive = 0.0
for v in xs: naive += v
def kahan(a):
    s = 0.0; c = 0.0
    for v in a:
        y = v - c; t = s + y; c = (t - s) - y; s = t
    return s
exact = math.fsum(xs)                      # ผลรวมแม่นยำของค่า float ที่เก็บไว้จริง
print(f"naive loop : {naive:.10f}  err vs fsum = {abs(naive - exact):.3e}")
print(f"np.sum     : {np.sum(xs):.10f}  err = {abs(np.sum(xs) - exact):.3e}   (pairwise)")
print(f"Kahan      : {kahan(xs):.10f}  err = {abs(kahan(xs) - exact):.3e}")
print(f"math.fsum  : {exact:.10f}")

# float32: ผลต่างยิ่งชัด
x32 = xs.astype(np.float32)
n32 = np.float32(0)
for v in x32: n32 += v
print("float32 naive:", n32, " np.sum float32:", np.sum(x32), " np.sum with float64 accumulator:", np.sum(x32, dtype=np.float64))

# อนุกรมฮาร์มอนิกใน float32 ค้างที่ค่าหนึ่ง เพราะ 1/n เล็กกว่าครึ่งหนึ่งของ spacing
s = np.float32(0); n = 0
while True:
    n += 1; t = s + np.float32(1) / np.float32(n)
    if t == s: break
    s = t
print(f"float32 harmonic sum stops growing at n = {n}, sum = {s:.4f}   (float64 sum to {n} = {sum(1/k for k in range(1, n+1)):.4f})")

# sum 1/k^2 (-> pi^2/6) ลำดับบวกมีผลใน float32
M = 2_000_000; k = np.arange(1, M + 1, dtype=np.float32); t = np.float32(1) / (k * k)
fwd = np.float32(0)
for v in t: fwd += v
bwd = np.float32(0)
for v in t[::-1]: bwd += v
true = math.fsum(1 / np.arange(1, M + 1, dtype=np.float64)**2)
print(f"sum 1/k^2, M={M}: forward {fwd:.7f}  backward {bwd:.7f}  float64 reference {true:.7f}")
print(f"errors: forward {abs(float(fwd) - true):.2e}  backward {abs(float(bwd) - true):.2e}")

# ภาพ: error ของผลรวมสะสมเมื่อ n เพิ่ม
ns = np.unique(np.logspace(2, 6, 25).astype(int)); e_naive = []; e_np = []
acc = 0.0; cum = np.cumsum(xs)               # cumsum คือ naive loop เร็วๆ
for n_ in ns:
    ex = n_ * 0.1; e_naive.append(abs(cum[n_ - 1] - ex) / ex); e_np.append(abs(np.sum(xs[:n_]) - ex) / ex)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].loglog(ns, np.array(e_naive) + 1e-18, "o-", ms=3, label="naive running sum"); ax[0].loglog(ns, np.array(e_np) + 1e-18, "s-", ms=3, label="np.sum (pairwise)")
ax[0].set_xlabel("n terms"); ax[0].set_ylabel("relative error"); ax[0].legend(fontsize=8); ax[0].grid(True, which="both", alpha=.3); ax[0].set_title("error of summing 0.1 repeatedly (float64)", fontsize=9)
K = 4_000_000; kk = np.arange(1, K + 1)
ax[1].semilogx(kk, np.cumsum(1 / kk.astype(np.float64)), label="float64")
ax[1].semilogx(kk, np.cumsum(1 / kk.astype(np.float32), dtype=np.float32), "--", label="float32")
ax[1].set_xlabel("n"); ax[1].set_title("harmonic series: float32 stalls near n = 2.1 million", fontsize=9); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
