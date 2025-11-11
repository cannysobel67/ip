import cv2
import numpy as np
from PIL import Image
from heapq import heapify, heappush, heappop
from collections import Counter
import pywt
import matplotlib.pyplot as plt

# Read grayscale image
img = cv2.imread('/Users/mvssdineshkumar/Desktop/ipi.png', 0)
if img is None:
    print("❌ Image not found! Check your path.")
    exit()

# ---------- DCT Compression ----------
img_f = np.float32(img) / 255.0
dct = cv2.dct(img_f)
idct = cv2.idct(dct)
cv2.imwrite("dct_compressed.jpg", idct * 255)

# ---------- DPCM Compression ----------
rows, cols = img.shape
dpcm = np.zeros_like(img)
for i in range(rows):
    for j in range(1, cols):
        dpcm[i, j] = img[i, j] - img[i, j - 1]
cv2.imwrite("dpcm_compressed.jpg", dpcm)

# ---------- Huffman Compression ----------
data = np.array(img).flatten()
freq = Counter(data)
heap = [[w, [sym, ""]] for sym, w in freq.items()]
heapify(heap)
while len(heap) > 1:
    lo = heappop(heap)
    hi = heappop(heap)
    for p in lo[1:]: p[1] = '0' + p[1]
    for p in hi[1:]: p[1] = '1' + p[1]
    heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])
codes = sorted(heappop(heap)[1:], key=lambda p: (len(p[-1]), p))
print("✅ Huffman Coding Done — Example Codes:", codes[:5])

# ---------- Haar Wavelet Compression ----------
coeffs = pywt.dwt2(img, 'haar')
cA, (cH, cV, cD) = coeffs
haar_recon = pywt.idwt2(coeffs, 'haar')
cv2.imwrite("haar_compressed.jpg", haar_recon)

# ---------- Display All ----------
plt.figure(figsize=(10, 6))

plt.subplot(2, 3, 1)
plt.title("Original")
plt.imshow(img, cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.title("DCT Compressed")
plt.imshow(idct, cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.title("DPCM Compressed")
plt.imshow(dpcm, cmap='gray')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.title("Huffman Example")
plt.text(0.1, 0.5, "Huffman Coding\nDone!", fontsize=12)
plt.axis('off')

plt.subplot(2, 3, 5)
plt.title("Haar Wavelet")
plt.imshow(haar_recon, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()

