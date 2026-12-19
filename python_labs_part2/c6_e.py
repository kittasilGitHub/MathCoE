import numpy as np
import matplotlib.pyplot as plt

# RGB -> YCbCr (ใช้ใน JPEG): การแปลงเชิงเส้นที่ผกผันได้ ค่า R,G,B อยู่ในช่วง [0, 1]
M = np.array([[0.299, 0.587, 0.114],
              [-0.168736, -0.331264, 0.5],
              [0.5, -0.418688, -0.081312]])
print("det M =", round(np.linalg.det(M), 4), " cond M =", round(np.linalg.cond(M), 2))
print("Y of pure red (1,0,0) =", (M @ [1, 0, 0])[0], "  Y of white =", round((M @ [1, 1, 1])[0], 4),
      " Cb, Cr of white =", (M @ [1, 1, 1])[1:].round(6))

# ภาพ A (คล้ายภาพถ่าย): สีเปลี่ยนช้าๆ แต่ความสว่างมีรายละเอียดคม (ขอบวงกลม ลายแถบ)
n = 128; yy, xx = np.mgrid[0:n, 0:n] / (n - 1)
color = np.stack([0.5 + 0.3 * np.sin(2 * xx + 1), 0.5 + 0.3 * np.cos(2 * yy), 0.5 + 0.3 * np.sin(2 * (xx + yy))], -1)
detail = 0.18 * (((xx - 0.4)**2 + (yy - 0.4)**2 < 0.06) * 1.0 + (np.sin(2 * np.pi * 12 * xx) > 0) * (yy > 0.7) - 0.5)
imgA = np.clip(color + detail[..., None], 0, 1)          # เพิ่มค่าเท่ากันทุกช่อง = เปลี่ยนเฉพาะ Y
# ภาพ B (ขอบสีคม): สี่เหลี่ยมสีแดง/น้ำเงิน/เขียวที่ความสว่างใกล้เคียงกัน
imgB = np.full((n, n, 3), 0.5)
imgB[(xx < 0.5) & (yy < 0.5)] = [0.8, 0.3, 0.3]; imgB[(xx >= 0.5) & (yy < 0.5)] = [0.3, 0.3, 0.8]
imgB[(xx < 0.5) & (yy >= 0.5)] = [0.3, 0.7, 0.3]; imgB[(xx >= 0.5) & (yy >= 0.5)] = [0.6, 0.5, 0.2]
imgB[(xx > 0.3) & (xx < 0.7) & (yy > 0.3) & (yy < 0.7)] = [0.3, 0.6, 0.6]
Minv = np.linalg.inv(M)

def down_up(ch):                                     # ลดความละเอียดลงครึ่งหนึ่ง (เฉลี่ย 2x2) แล้วขยายกลับ
    small = ch.reshape(n // 2, 2, n // 2, 2).mean((1, 3))
    return np.kron(small, np.ones((2, 2)))
def psnr(a, b): return 10 * np.log10(1 / np.mean((a - b)**2))
def test(img):
    ycc = img @ M.T                                  # คูณทุกพิกเซลพร้อมกัน
    assert np.abs(ycc @ Minv.T - img).max() < 1e-12  # แปลงไปกลับได้ไม่สูญเสีย
    c = ycc.copy(); c[..., 1] = down_up(ycc[..., 1]); c[..., 2] = down_up(ycc[..., 2])
    l = ycc.copy(); l[..., 0] = down_up(ycc[..., 0])
    rgb = np.stack([down_up(img[..., k]) for k in range(3)], -1)
    return ycc, np.clip(c @ Minv.T, 0, 1), (psnr(img, np.clip(c @ Minv.T, 0, 1)),
           psnr(img, np.clip(l @ Minv.T, 0, 1)), psnr(img, rgb))
print("PSNR (dB):      halve Cb,Cr (50% data) | halve Y (75% data) | halve R,G,B (25% data)")
for name, im in (("A photo-like", imgA), ("B colour-edge", imgB)):
    ycc, rec, p = test(im)
    print(f"image {name:14s}  {p[0]:8.1f}            {p[1]:8.1f}            {p[2]:8.1f}")
ycc, rec, _ = test(imgA); img = imgA

fig, ax = plt.subplots(1, 5, figsize=(13, 2.9))
for a, I, t, kw in ((ax[0], img, "RGB original", {}), (ax[1], ycc[..., 0], "Y (luma)", dict(cmap="gray")),
                    (ax[2], ycc[..., 1], "Cb", dict(cmap="gray")), (ax[3], ycc[..., 2], "Cr", dict(cmap="gray")),
                    (ax[4], rec, "Y full, Cb/Cr halved", {})):
    a.imshow(I, **kw); a.set_title(t, fontsize=9); a.axis("off")
plt.tight_layout(); plt.show()
