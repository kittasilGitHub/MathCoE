import numpy as np

def Rot3(deg, pivot=(0, 0)):                       # หมุนรอบจุดหมุนด้วยพิกัด homogeneous
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    T = lambda tx, ty: np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1.]])
    return T(*pivot) @ R @ T(-pivot[0], -pivot[1])

print("ex3:", (Rot3(90, (1, 0)) @ [2, 0, 1])[:2].round(6))
print("ex4:", (Rot3(30, (2, 1)) @ [4, 1, 1])[:2].round(4))

# ข้อ 5: เมทริกซ์ 3x5 อันดับ 2 -> nullity = 3
rng = np.random.default_rng(0)
A = rng.normal(size=(3, 2)) @ rng.normal(size=(2, 5))
_, s, Vt = np.linalg.svd(A); r = int(np.sum(s > 1e-10))
print("ex5: rank =", r, " nullity =", 5 - r, " A @ null ~ 0:", np.allclose(A @ Vt[r:].T, 0))

# ข้อ 6: สีแดงล้วน (255, 0, 0) ใน YCbCr
M = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]])
ycc = M @ np.array([255., 0, 0])
print("ex6: (Y, Cb, Cr) =", ycc.round(2), " back to RGB:", (np.linalg.inv(M) @ ycc).round(6))

# ข้อ 7: คู่มุมที่ทำให้ Rx กับ Rz สลับที่กันได้
def Rx(d): c, s = np.cos(np.radians(d)), np.sin(np.radians(d)); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def Rz(d): c, s = np.cos(np.radians(d)), np.sin(np.radians(d)); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
ang = (0, 45, 90, 180, 270)
print("ex7: commuting pairs (a, b):",
      [(a, b) for a in ang for b in ang if np.allclose(Rx(a) @ Rz(b), Rz(b) @ Rx(a))])

# ข้อ 8: F R(theta) F^-1 = R(-theta) เมื่อ F เป็นการสะท้อนแกน y
th = np.radians(40)
R = lambda t: np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
F = np.diag([-1., 1.])
print("ex8: F R(40°) F = R(-40°):", np.allclose(F @ R(th) @ F, R(-th)))
