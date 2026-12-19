import numpy as np

def eig(M):                                   # np.linalg.eig แต่ตัดส่วนจินตภาพทิ้งเมื่อค่าเฉพาะเป็นจำนวนจริง
    w, V = np.linalg.eig(M)
    return (w.real, V.real) if np.all(np.abs(w.imag) < 1e-12) else (w, V)

# Fibonacci: [F(n+1), F(n)] = [[1,1],[1,0]] [F(n), F(n-1)]
F = np.array([[1, 1], [1, 0]], dtype=float)
w, V = eig(F)
print("eigenvalues:", w.round(6), " golden ratio =", round((1 + 5**0.5) / 2, 6))

def fib_matrix(n):                      # ยกกำลังเมทริกซ์ด้วยจำนวนเต็ม (แม่นยำ)
    M = np.array([[1, 1], [1, 0]], dtype=object); R = np.array([[1, 0], [0, 1]], dtype=object)
    while n:
        if n & 1: R = R.dot(M)
        M = M.dot(M); n >>= 1
    return R[0, 1]
def fib_eigen(n):                       # F(n) = (phi^n - psi^n) / sqrt(5)  (สูตรของ Binet จากค่าเฉพาะ)
    phi, psi = w
    return ((phi**n - psi**n) / np.sqrt(5)).real
for n in (10, 30, 70, 90):
    print(f"n = {n:2d}  exact = {fib_matrix(n)}   eigen formula = {fib_eigen(n):.6e}"
          f"   rel.err = {abs(fib_eigen(n) - int(fib_matrix(n))) / int(fib_matrix(n)):.1e}")
print("F(n+1)/F(n) for n = 5, 10, 20:", [round(fib_matrix(n + 1) / fib_matrix(n), 6) for n in (5, 10, 20)])
print("|lambda2| =", abs(w).min().round(4), "-> contributes less and less; growth rate set by |lambda1| =", abs(w).max().round(4))

# ตรวจ  A = V Lambda V^-1
print("V diag(lambda) V^-1 == F:", np.allclose(V @ np.diag(w) @ np.linalg.inv(V), F))
