import numpy as np

# ข้อ 2: จำแนกระบบ [[1,2],[2,4]] x = b
A = np.array([[1., 2], [2, 4]])
for b in ([3, 6], [3, 7]):
    rA, rAb = np.linalg.matrix_rank(A), np.linalg.matrix_rank(np.c_[A, b])
    print("ex2: b =", b, "-> rank A =", rA, " rank [A|b] =", rAb,
          "=> infinitely many" if rA == rAb else "=> no solution")

# ข้อ 3: 2x + y - z = 3 ; x - y + z = 0 ; x + y + z = 6
print("ex3:", np.linalg.solve([[2, 1, -1], [1, -1, 1], [1, 1, 1]], [3, 0, 6]))

# ข้อ 5: บันไดตัวต้านทาน Rs = 1 -> ทฤษฎี r = 2 - sqrt(3)
n = 30; A = 4 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1); A[-1, -1] = 3
V = np.zeros(n); V[0] = 10; i = np.linalg.solve(A, V)
print("ex5: ratio =", round(i[1] / i[0], 4), " theory 2 - sqrt3 =", round(2 - np.sqrt(3), 4))

# ข้อ 6, 7: กำลังสองน้อยที่สุดของ (0,1) (1,2.9) (2,5.1) (3,7.0)
x = np.array([0, 1, 2, 3.]); y = np.array([1, 2.9, 5.1, 7.0])
M = np.c_[x, np.ones(4)]; c = np.linalg.lstsq(M, y, rcond=None)[0]
print("ex6: slope, intercept =", c.round(4), " (hand: 2.02, 0.97)")
print("ex7: A^T r = 0:", bool(np.allclose(M.T @ (y - M @ c), 0)))

# ข้อ 8: สถานีกระจายตัวดี vs เรียงชิดกัน (วางบนวงกลมรัศมี 10)
def stations(angles): a = np.radians(angles); return 10 * np.c_[np.cos(a), np.sin(a)]
true = np.array([3., 4.]); rng = np.random.default_rng(0)
for name, ang in (("spread 0/120/240", (0, 120, 240)), ("clustered 0/15/30", (0, 15, 30))):
    P = stations(ang); A = 2 * (P[1:] - P[0]); errs = []
    for _ in range(2000):
        d = np.linalg.norm(P - true, axis=1) + rng.normal(0, 0.1, 3)
        b = d[0]**2 - d[1:]**2 + (P[1:]**2).sum(1) - (P[0]**2).sum()
        errs.append(np.linalg.norm(np.linalg.solve(A, b) - true))
    print(f"ex8: {name:18s} cond(A) = {np.linalg.cond(A):7.1f}  RMS error = {np.sqrt(np.mean(np.square(errs))):.3f} m")
