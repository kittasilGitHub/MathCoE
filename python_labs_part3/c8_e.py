import numpy as np
import matplotlib.pyplot as plt

l1, l2 = 1.0, 0.8
def fk(q): return np.array([l1*np.cos(q[0]) + l2*np.cos(q[0]+q[1]), l1*np.sin(q[0]) + l2*np.sin(q[0]+q[1])])
def jac(q):
    s1, c1, s12, c12 = np.sin(q[0]), np.cos(q[0]), np.sin(q[0]+q[1]), np.cos(q[0]+q[1])
    return np.array([[-l1*s1 - l2*s12, -l2*s12], [l1*c1 + l2*c12, l2*c12]])

q = np.array([0.5, 0.8])
J = jac(q)
Jn = np.column_stack([(fk(q + 1e-6*e) - fk(q - 1e-6*e)) / 2e-6 for e in np.eye(2)])
print("analytic J =\n", J.round(4)); print("max |J - numeric| =", f"{np.abs(J - Jn).max():.1e}")
print("tip position =", fk(q).round(4), " tip velocity for qdot=(0.1,0.2):", (J @ [0.1, 0.2]).round(4))
print("det J = l1*l2*sin(q2) =", round(np.linalg.det(J), 4), "=", round(l1*l2*np.sin(q[1]), 4))

# Inverse kinematics ด้วย Newton: q <- q + J^-1 (target - fk(q))
def ik(target, q0, tol=1e-10, maxit=50):
    q = np.array(q0, float)
    for k in range(maxit):
        err = target - fk(q)
        if np.linalg.norm(err) < tol: return q, k
        q = q + np.linalg.solve(jac(q), err)
    return q, maxit
target = np.array([1.2, 0.9])
qs, it = ik(target, [0.3, 0.6])
print("IK:", qs.round(6), "iterations", it, " check fk =", fk(qs).round(8))

# เข้าใกล้ singularity: แขนเหยียดตรง q2 -> 0 : det J -> 0, cond(J) -> infinity
print("q2(rad)   det J     cond(J)")
for q2 in (1.0, 0.3, 0.1, 0.01, 0.001):
    Jq = jac(np.array([0.5, q2])); print(f"{q2:7.3f}  {np.linalg.det(Jq):8.5f}  {np.linalg.cond(Jq):10.1f}")
# ที่ singular ปลายแขนเคลื่อนที่ตามทิศรัศมีไม่ได้ (rank = 1)
Js = jac(np.array([0.5, 0.0])); print("at q2=0: rank =", np.linalg.matrix_rank(Js), " reach =", l1 + l2)

# ความเร็วข้อต่อที่ต้องใช้เมื่อสั่งให้ปลายแขนเคลื่อนที่ 0.2 m/s ตามแกน x (q1 = 0) เมื่อ q2 ต่างๆ
v = np.array([0.2, 0.0])
for q2 in (1.0, 0.1, 0.01):
    qd = np.linalg.solve(jac(np.array([0.0, q2])), v); print(f"q2={q2:5.2f}: joint speeds needed = {qd.round(2)} rad/s  (norm {np.linalg.norm(qd):.2f})")
# Damped least squares (ใกล้ singular): qdot = J^T (J J^T + mu^2 I)^-1 v
q_s = np.array([0.0, 0.01]); Js = jac(q_s); v = np.array([0.2, 0.0])   # ทิศที่ทำไม่ได้
qd_dls = Js.T @ np.linalg.solve(Js @ Js.T + 0.05**2 * np.eye(2), v)
print("direct solve joint speeds for x-direction at q2=0.01:", np.linalg.solve(Js, v).round(1), " damped:", qd_dls.round(3))

# วาดแขน และ ellipse ความเร็ว (J @ วงกลมหนึ่งหน่วย)
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
th = np.linspace(0, 2*np.pi, 200); circ = np.vstack([np.cos(th), np.sin(th)])
for q2, c in [(1.2, "tab:blue"), (0.5, "tab:green"), (0.15, "tab:red")]:
    qq = np.array([0.4, q2]); p1 = np.array([l1*np.cos(qq[0]), l1*np.sin(qq[0])]); p2 = fk(qq)
    ax[0].plot([0, p1[0], p2[0]], [0, p1[1], p2[1]], "o-", color=c, label=f"q2={q2}")
    e = jac(qq) @ circ * 0.35; ax[0].plot(p2[0] + e[0], p2[1] + e[1], color=c, lw=1)
ax[0].set_aspect("equal"); ax[0].legend(fontsize=8); ax[0].set_title("arm poses and velocity ellipses (scaled)", fontsize=9)
q2s = np.linspace(0.02, np.pi - 0.02, 200)
ax[1].semilogy(q2s, [np.linalg.cond(jac(np.array([0.5, a]))) for a in q2s]); ax[1].set_xlabel("q2 (rad)"); ax[1].set_ylabel("cond(J)")
ax[1].set_title("condition number blows up at q2 = 0 and pi (singular)", fontsize=9); ax[1].grid(True, which="both", alpha=.3)
plt.tight_layout(); plt.show()
