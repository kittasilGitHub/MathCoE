import numpy as np
import matplotlib.pyplot as plt

def Rx(d): c, s = np.cos(np.radians(d)), np.sin(np.radians(d)); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def Rz(d): c, s = np.cos(np.radians(d)), np.sin(np.radians(d)); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

R = Rx(90) @ Rz(90)
print("R is orthogonal:", np.allclose(R.T @ R, np.eye(3)), " det =", round(np.linalg.det(R), 6))
e1 = np.array([1., 0, 0])
print("Rx(90) @ Rz(90) @ e1 =", (Rx(90) @ Rz(90) @ e1).round(6), "  (rotate about z first)")
print("Rz(90) @ Rx(90) @ e1 =", (Rz(90) @ Rx(90) @ e1).round(6), "  (rotate about x first)")
print("difference ||RxRz - RzRx|| =", round(np.linalg.norm(Rx(90) @ Rz(90) - Rz(90) @ Rx(90)), 4))
for a, b in ((90, 90), (30, 60), (180, 180), (0, 70)):
    print(f"Rx({a}) and Rz({b}) commute:", np.allclose(Rx(a) @ Rz(b), Rz(b) @ Rx(a)))

# กล่อง 3 มิติ หมุนสองลำดับ
corner = np.array([[x, y, z] for x in (0, 2) for y in (0, 1) for z in (0, 0.5)], float).T
edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(corner[:, i] != corner[:, j]) == 1]
fig = plt.figure(figsize=(9, 3.6))
for k, (M, t) in enumerate(((np.eye(3), "original"), (Rx(90) @ Rz(90), "Rz then Rx"),
                            (Rz(90) @ Rx(90), "Rx then Rz"))):
    ax = fig.add_subplot(1, 3, k + 1, projection="3d"); P = M @ corner
    for i, j in edges: ax.plot(*P[:, [i, j]], "C0")
    ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_zlim(-2, 2); ax.set_title(t, fontsize=9)
    ax.set_box_aspect((1, 1, 1))
plt.tight_layout(); plt.show()
