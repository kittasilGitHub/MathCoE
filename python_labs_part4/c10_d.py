import numpy as np, time
import scipy.sparse as sp, scipy.sparse.linalg as spl
import matplotlib.pyplot as plt

def plate(m, top=100.0):
    """แผ่นโลหะสี่เหลี่ยม: ขอบบน = top องศา ขอบอื่น = 0 ; จุดภายใน m x m ; 4 T_ij - (เพื่อนบ้านสี่ทิศ) = ค่าขอบ"""
    I = sp.identity(m, dtype=float, format="csr"); T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m), format="csr")
    A = sp.kron(I, T) + sp.kron(T, I)                       # 5-point Laplacian (แถวที่ i ของกริดคือ index i*m+j)
    b = np.zeros((m, m)); b[0, :] = top                      # แถวบนสุดติดกับขอบร้อน
    return A.tocsr(), b.ravel()

m = 40; A, b = plate(m)
n = m * m
print(f"grid {m}x{m}: unknowns n = {n}, nonzeros = {A.nnz} ({100*A.nnz/n**2:.2f}% of {n**2} entries), dense storage = {n**2*8/1e6:.1f} MB, sparse = {(A.data.nbytes + A.indices.nbytes + A.indptr.nbytes)/1e6:.2f} MB")
T = spl.spsolve(A.tocsc(), b); print("direct sparse solve: residual =", f"{np.linalg.norm(A @ T - b):.1e}", "  max T =", T.max().round(3), "  mean T =", T.mean().round(3))
Td = np.linalg.solve(A.toarray(), b); print("dense vs sparse solution max diff =", f"{np.abs(T - Td).max():.1e}")
c = T.reshape(m, m)[m//2-1:m//2+1, m//2-1:m//2+1]; print("temperature at the 4 central nodes: mean =", round(c.mean(), 3), "  (the continuous solution at the centre is exactly 25 by symmetry of the four sides)")

# จำนวนรอบของ Jacobi / Gauss-Seidel / CG เมื่อกริดละเอียดขึ้น
def jacobi_count(A, b, tol=1e-6):
    Dinv = 1 / A.diagonal(); R = A - sp.diags(A.diagonal()); x = np.zeros_like(b); r0 = np.linalg.norm(b); k = 0
    while np.linalg.norm(b - A @ x) > tol * r0 and k < 200000: x = Dinv * (b - R @ x); k += 1
    return k
def cg_count(A, b, tol=1e-6):
    its = [0]; spl.cg(A, b, rtol=tol, callback=lambda xk: its.__setitem__(0, its[0] + 1)); return its[0]
print("   m   unknowns   Jacobi iters   CG iters   cond(A) (est.)")
rows = []
for mm in (10, 20, 40):
    Am, bm = plate(mm); kj = jacobi_count(Am, bm); kc = cg_count(Am, bm)
    w = np.linalg.eigvalsh(Am.toarray()); kappa = w[-1] / w[0]; rows.append((mm, kj, kc, kappa))
    print(f"{mm:4d}  {mm*mm:8d}   {kj:12d}   {kc:8d}   {kappa:8.0f}")
print("ratio Jacobi iterations when m doubles:", round(rows[1][1] / rows[0][1], 2), round(rows[2][1] / rows[1][1], 2), "(~4: iterations ~ m^2)")
print("ratio CG iterations when m doubles:    ", round(rows[1][2] / rows[0][2], 2), round(rows[2][2] / rows[1][2], 2), "(~2: iterations ~ m)")

# เวลา: ตรง (sparse LU) เทียบกับ dense สำหรับ m = 40
t0 = time.perf_counter(); spl.spsolve(A.tocsc(), b); ts = time.perf_counter() - t0
Ad = A.toarray(); t0 = time.perf_counter(); np.linalg.solve(Ad, b); td = time.perf_counter() - t0
print("sparse direct faster than dense by at least 5x:", td / ts >= 5)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
im = ax[0].imshow(T.reshape(m, m), cmap="inferno", origin="upper"); plt.colorbar(im, ax=ax[0], label="temperature (deg)"); ax[0].set_title("steady-state temperature (hot top edge)", fontsize=9)
ax[1].loglog([r[0]**2 for r in rows], [r[1] for r in rows], "o-", label="Jacobi (~ m^2)"); ax[1].loglog([r[0]**2 for r in rows], [r[2] for r in rows], "s-", label="CG (~ m)")
ax[1].set_xlabel("unknowns n = m^2"); ax[1].set_ylabel("iterations to 1e-6"); ax[1].legend(fontsize=8); ax[1].grid(True, which="both", alpha=.3); ax[1].set_title("iteration counts as the grid gets finer", fontsize=9)
plt.tight_layout(); plt.show()
