import numpy as np

# ข้อ 2: นอร์มของ (1, -2, 2)
w = np.array([1., -2., 2.])
print("ex2:", [float(np.linalg.norm(w, p)) for p in (1, 2, np.inf)])

# ข้อ 3: โปรเจกต์ (3, 4) ลงบน (1, 1)
u = np.array([3., 4.]); v = np.array([1., 1.])
proj = (u @ v) / (v @ v) * v
print("ex3: proj =", proj, " residual =", u - proj)

# ข้อ 5: ผลรวมเวกเตอร์ในแอปแนะนำ: สอง query ต่างกันให้เอกสารที่ดีที่สุดคนละฉบับ
docs = ["python code for chip design and python simulation",
        "chip design uses python scripts and simulation tools",
        "the cat sat on the mat and the cat slept",
        "linear algebra and vectors for machine learning",
        "python vectors and matrices for machine learning code",
        "the dog sat on the mat"]
vocab = sorted({w for d in docs for w in d.split()} | {"verilog"})
D = np.array([[d.split().count(x) for x in vocab] for d in docs], float)
q = np.array([("chip simulation python").split().count(x) for x in vocab], float)
s = D @ q / (np.linalg.norm(D, axis=1) * np.linalg.norm(q))
print("ex5: scores =", s.round(3), " best =", np.argmax(s))

# ข้อ 6: std ของ cos ระหว่างเวกเตอร์สุ่มในมิติ n เป็น ~ 1/sqrt(n)
rng = np.random.default_rng(0)
for n in (100, 10000):
    A = rng.normal(size=(2000, n)); B = rng.normal(size=(2000, n))
    c = (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
    print(f"ex6: n = {n:5d}  std(cos) = {c.std():.4f}  1/sqrt(n) = {n**-0.5:.4f}")

# ข้อ 7: Cauchy-Schwarz และสามเหลี่ยม  |a+b| <= |a| + |b|
A = rng.normal(size=(50000, 3)); B = rng.normal(size=(50000, 3))
nA, nB = np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1)
print("ex7: CS holds:", bool(np.all(np.abs((A * B).sum(1)) <= nA * nB + 1e-12)),
      " triangle holds:", bool(np.all(np.linalg.norm(A + B, axis=1) <= nA + nB + 1e-12)))

# ข้อ 8: สัดส่วนพื้นที่หน้าจานของทรงกลมที่สว่างเกิน 0.5 เมื่อแสงมาจากด้านบน (0,0,1)
N = 2000
x, y = np.meshgrid(np.linspace(-1, 1, N), np.linspace(-1, 1, N))
inside = x**2 + y**2 <= 1
z = np.sqrt(np.clip(1 - x**2 - y**2, 0, None))
print("ex8: fraction brighter than 0.5 =", round((z[inside] > 0.5).mean(), 4), " exact = 0.75")
