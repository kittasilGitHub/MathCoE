import numpy as np

# นอร์มต่างชนิด
v = np.array([3, -4, 12])
print("L1 =", np.linalg.norm(v, 1), " L2 =", np.linalg.norm(v), " Linf =", np.linalg.norm(v, np.inf))  # 19 13 12

# Cosine similarity ของเอกสาร (นับคำ: [python, chip, math])
doc1, doc2, doc3 = np.array([3, 0, 2]), np.array([2, 0, 1]), np.array([0, 4, 0])
cos = lambda a, b: a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
print(round(cos(doc1, doc2), 3), round(cos(doc1, doc3), 3))      # 0.992 0.0

# Dot และ Cross product
a, b = np.array([1, 0, 0]), np.array([0, 1, 0])
print(np.dot(a, b), np.cross(a, b))                              # 0 [0 0 1]

# Projection ของ u บน v
u, v = np.array([2., 3.]), np.array([4., 0.])
proj = (u @ v) / (v @ v) * v
print("proj =", proj, " residual . v =", (u - proj) @ v)         # [2. 0.]  0.0

# พื้นที่สามเหลี่ยมจาก cross product (3D)
P, Q, R = np.array([0,0,0.]), np.array([2,0,0.]), np.array([0,3,0.])
print("area =", 0.5 * np.linalg.norm(np.cross(Q - P, R - P)))    # 3.0

# k-NN: จุดใกล้ที่สุดภายใต้นอร์มต่างกัน
pts = np.array([[1, 5], [4, 4], [6.5, 0]]); q = np.array([0, 0])
for p in (1, 2, np.inf):
    print(p, np.argmin(np.linalg.norm(pts - q, ord=p, axis=1)))
